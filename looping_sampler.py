"""Temporal tiled sampling for long MiniMax H3 audio-video generations."""

import logging
import os
import re

import torch

try:
    from safetensors import safe_open as _st_open
except ImportError:  # ComfyUI always ships safetensors; belt and braces
    _st_open = None

import comfy.model_management
import comfy.nested_tensor
import comfy.sample
import comfy.utils
import folder_paths
import latent_preview
from comfy_api.latest import io
from comfy_extras.nodes_custom_sampler import Guider_Basic

from .nodes import (
    AUDIO_HZ,
    FPS,
    MiniMaxH3MotionContext,
    MiniMaxH3MotionContextSaveLatent,
    _ensure_layout_ok,
    _st_load,
    _pixel_frames,
    _steps_for_frames,
    _streams_from_latent,
)

_LOG = logging.getLogger("h3_motion_context")

DECODE_TILE_SIZES = (256, 384, 512, 768, 1024, 1536, 2048)
DECODE_TILE_OVERLAP_MIN = 64
AUTO_DECODE_TILE_SIZE = 256


def _checkpoint_path_parts(checkpoint_prefix):
    prefix = (checkpoint_prefix or "").strip().strip('"').strip("'")
    if not prefix:
        raise ValueError(
            "h3_motion_context: checkpoint_prefix is empty; checkpointing "
            "is disabled")
    return folder_paths.get_save_image_path(
        prefix, folder_paths.get_output_directory())[:2]


def _save_tile_checkpoint(latent, checkpoint_prefix, tile_number,
                          metadata=None):
    saved = MiniMaxH3MotionContextSaveLatent().save(
        latent, checkpoint_prefix, clip_index=tile_number, metadata=metadata)
    return saved["result"][0]


def _latest_tile_checkpoint(checkpoint_prefix):
    folder, filename = _checkpoint_path_parts(checkpoint_prefix)
    pattern = re.compile(
        r"^%s_(\d{5})\.safetensors$" % re.escape(filename))
    matches = []
    for name in os.listdir(folder):
        match = pattern.match(name)
        if match:
            path = os.path.join(folder, name)
            matches.append((path, int(match.group(1))))
    if not matches:
        raise FileNotFoundError(
            "h3_motion_context: no looping checkpoints for %r in %s. "
            "Run the sampler with checkpointing enabled first."
            % (checkpoint_prefix, folder))
    return max(matches, key=lambda item: (os.stat(item[0]).st_mtime_ns,
                                          item[1]))


def _tile_checkpoint_path(checkpoint_prefix, tile_number):
    folder, filename = _checkpoint_path_parts(checkpoint_prefix)
    path = os.path.join(folder, "%s_%05d.safetensors"
                        % (filename, int(tile_number)))
    if not os.path.isfile(path):
        raise FileNotFoundError(
            "h3_motion_context: no checkpoint for tile %d at %s"
            % (int(tile_number), path))
    return path


def _load_tile_checkpoint(checkpoint_prefix, tile_number):
    if _st_load is None:
        raise RuntimeError(
            "h3_motion_context: safetensors is not available; cannot "
            "load looping checkpoints.")
    path = _tile_checkpoint_path(checkpoint_prefix, tile_number)
    data = _st_load(path)
    if "video" not in data or "audio" not in data:
        raise ValueError(
            "h3_motion_context: %s is not a looping H3 checkpoint "
            "(missing video/audio streams)." % path)
    metadata = {}
    if _st_open is not None:
        with _st_open(path, framework="pt", device="cpu") as handle:
            metadata = handle.metadata() or {}
    latent = {
        "samples": comfy.nested_tensor.NestedTensor([
            data["video"], data["audio"],
        ])
    }
    return latent, metadata, path


def _autogrow_values(values, prefix):
    return {
        int(name.removeprefix(prefix)): value
        for name, value in (values or {}).items()
        if value is not None
    }


def _audio_steps_for_frames(frame_count):
    return round(frame_count / float(FPS) * AUDIO_HZ)


def _has_hard_end_anchor(conditioning, frame_count):
    for entry in conditioning:
        values = entry[1]
        source_frame_count = int(
            values.get("minimax_frame_count", frame_count))
        for keyframe in values.get("minimax_keyframes", []):
            if _keyframe_position(keyframe) == source_frame_count - 1:
                return True
    return False


def _slice_latent_prefix(latent, end_frames):
    """Keep the AV latent prefix ending at an H3 pixel-frame boundary."""
    parts = _streams_from_latent(latent)
    if len(parts) != 2 or parts[0].ndim != 5 or parts[1].ndim != 4:
        raise ValueError(
            "h3_motion_context: expected an H3 joint AV latent to slice")
    video, audio = parts
    video_steps = _steps_for_frames(int(end_frames))
    if video_steps is None:
        raise ValueError(
            "h3_motion_context: settling-tail cut at %d frames is not a "
            "whole H3 video latent boundary" % end_frames)
    audio_steps = _audio_steps_for_frames(int(end_frames))
    if video_steps > video.shape[2] or audio_steps > audio.shape[-1]:
        raise ValueError(
            "h3_motion_context: settling-tail cut at %d frames exceeds the "
            "available AV latent" % end_frames)
    out = latent.copy()
    out["samples"] = type(latent["samples"])([
        video[:, :, :video_steps].clone(),
        audio[:, :, :, :audio_steps].clone(),
    ])
    return out, video_steps, audio_steps


def _copy_latent(latent, device=None):
    parts = _streams_from_latent(latent)
    if len(parts) != 2:
        raise ValueError(
            "h3_motion_context: the looping sampler needs an H3 joint "
            "video/audio latent")
    copied = latent.copy()
    if device is None:
        tensors = [part.clone() for part in parts]
    else:
        tensors = [part.to(device).clone() for part in parts]
    copied["samples"] = comfy.nested_tensor.NestedTensor(tensors)
    return copied


def _keyframe_position(keyframe):
    # Accept the marker written by pre-0.34 local versions when recovering a
    # saved conditioning, then normalize it to ComfyUI's native field below.
    p = keyframe.get("motion_context_index",
                     keyframe.get("resolved_frame_index"))
    if p is None:
        raise ValueError(
            "h3_motion_context: a keyframe has no resolved frame index")
    return int(p)


def _conditioning_for_tile(conditioning, tile_index, tiles, frame_count,
                           tile_specific):
    """Keep only the endpoints that belong to this temporal tile."""
    out = []
    for entry in conditioning:
        copied = list(entry)
        values = entry[1].copy()
        source_frame_count = int(values.get("minimax_frame_count", frame_count))
        keyframes = []
        for keyframe in values.get("minimax_keyframes", []):
            p = _keyframe_position(keyframe)
            if p == 0:
                keep = tile_index == 0
                target = 0
            elif p == source_frame_count - 1:
                keep = tile_specific or tile_index == tiles - 1
                target = frame_count - 1
            else:
                raise ValueError(
                    "h3_motion_context: looping inputs may contain only "
                    "first/last FL2VA anchors; got frame %d of %d"
                    % (p, source_frame_count))
            if keep:
                kept = keyframe.copy()
                kept.pop("motion_context_index", None)
                kept["resolved_frame_index"] = target
                keyframes.append(kept)

        if keyframes:
            values["minimax_keyframes"] = keyframes
            values["minimax_frame_count"] = frame_count
        else:
            values.pop("minimax_keyframes", None)
            values.pop("minimax_frame_count", None)
        copied[1] = values
        out.append(copied)

    if any(entry[1].get("minimax_keyframes") for entry in out):
        _ensure_layout_ok()
    return out


def _sample_tile(model, conditioning, sampler, sigmas, latent, seed):
    latent_image = comfy.sample.fix_empty_latent_channels(
        model, latent["samples"], latent.get("downscale_ratio_spacial"),
        latent.get("downscale_ratio_temporal"))
    sampled_latent = latent.copy()
    sampled_latent["samples"] = latent_image
    batch_inds = latent.get("batch_index")
    noise = comfy.sample.prepare_noise(latent_image, seed, batch_inds)

    guider = Guider_Basic(model)
    guider.set_conds(conditioning)
    callback = latent_preview.prepare_callback(model, sigmas.shape[-1] - 1)
    samples = guider.sample(
        noise, latent_image, sampler, sigmas,
        denoise_mask=latent.get("noise_mask"), callback=callback,
        disable_pbar=not comfy.utils.PROGRESS_BAR_ENABLED, seed=seed)
    sampled_latent.pop("downscale_ratio_spacial", None)
    sampled_latent.pop("downscale_ratio_temporal", None)
    sampled_latent["samples"] = samples.to(
        comfy.model_management.intermediate_device())
    return sampled_latent


def _decode_video(vae, latent, decode_options=None):
    video = _streams_from_latent(latent)[0]
    if decode_options is None:
        images = vae.decode(video)
    else:
        images = vae.decode(video, vae_options={
            "decode_options": decode_options,
        })
    if images.ndim == 5:
        images = images.reshape(
            -1, images.shape[-3], images.shape[-2], images.shape[-1])
    return images


def _resolve_decode_options(vae, video, decode_mode, decode_tile_size):
    if str(decode_mode or "auto") == "advanced":
        tile_size = int(decode_tile_size)
        if tile_size not in DECODE_TILE_SIZES:
            raise ValueError(
                "h3_motion_context: decode_tile_size must be one of %s"
                % ", ".join(str(value) for value in DECODE_TILE_SIZES))
    else:
        # The H3 VAE's native tile is 256 pixels. Larger tiles can pass the
        # Python-side validation but still exceed limits in the selected
        # device attention kernel; free VRAM is not a sufficient safety test.
        tile_size = AUTO_DECODE_TILE_SIZE
        _LOG.info(
            "h3_motion_context: auto H3 VAE decode uses the conservative "
            "%d pixel spatial tile; larger tiles require Advanced mode",
            tile_size)

    tile_overlap = max(DECODE_TILE_OVERLAP_MIN, tile_size // 4)
    _LOG.info(
        "h3_motion_context: VAE decode uses %d pixel spatial tiles with "
        "%d pixel overlap and native H3 temporal chunks",
        tile_size, tile_overlap)
    return {"tile_size": tile_size, "tile_overlap": tile_overlap}


def _decode_audio(audio_vae, latent):
    audio = _streams_from_latent(latent)[1]
    waveform = audio_vae.decode(audio).movedim(-1, 1)
    sample_rate = int(getattr(
        audio_vae, "audio_sample_rate_output",
        getattr(audio_vae, "audio_sample_rate", 32000)))
    return waveform, sample_rate


def _trim_decoded(images, waveform, sample_rate, head_trim, tail_trim,
                  frame_count, delivered_start, delivered_end):
    if images.shape[0] < frame_count:
        raise ValueError(
            "h3_motion_context: video VAE decoded %d frames, expected %d"
            % (images.shape[0], frame_count))
    end = frame_count - tail_trim
    images = images[head_trim:end]
    start = round(head_trim / FPS * sample_rate)
    want = (round(delivered_end / FPS * sample_rate)
            - round(delivered_start / FPS * sample_rate))
    missing = start + want - waveform.shape[-1]
    if missing > 0:
        max_missing = max(1, round(sample_rate / AUDIO_HZ))
        if missing > max_missing:
            raise ValueError(
                "h3_motion_context: audio VAE decoded %.4fs, but this "
                "tile needs %.4fs after its context and settling trims"
                % (waveform.shape[-1] / sample_rate,
                   (start + want) / sample_rate))
        _LOG.warning(
            "h3_motion_context: padding %d decoded audio samples for "
            "latent/frame rounding", missing)
        waveform = torch.nn.functional.pad(waveform, (0, missing))
    if waveform.shape[-1] < start + want:
        raise ValueError(
            "h3_motion_context: audio VAE decoded %.4fs, but this tile needs "
            "%.4fs after its context and settling trims"
            % (waveform.shape[-1] / sample_rate,
               (start + want) / sample_rate))
    return images.cpu(), waveform[..., start:start + want].cpu()


def _decode_and_assemble(sampled_tiles, vae, audio_vae, decode_mode,
                          decode_tile_size):
    first_video = _streams_from_latent(sampled_tiles[0][0])[0]
    decode_options = _resolve_decode_options(
        vae, first_video, decode_mode, decode_tile_size)
    image_chunks = []
    audio_chunks = []
    sample_rate = None
    delivered_start = 0
    for tile_index, (sampled, head_trim, tail_trim,
                     frame_count) in enumerate(sampled_tiles):
        comfy.model_management.throw_exception_if_processing_interrupted()
        images = _decode_video(vae, sampled, decode_options)
        waveform, tile_sample_rate = _decode_audio(audio_vae, sampled)
        if sample_rate is None:
            sample_rate = tile_sample_rate
        elif sample_rate != tile_sample_rate:
            raise ValueError(
                "h3_motion_context: audio sample rate changed between tiles")
        delivered_end = delivered_start + frame_count - head_trim - tail_trim
        images, waveform = _trim_decoded(
            images, waveform, sample_rate, head_trim, tail_trim, frame_count,
            delivered_start, delivered_end)
        image_chunks.append(images)
        audio_chunks.append(waveform)
        delivered_start = delivered_end
        _LOG.info(
            "h3_motion_context: decoded tile %d/%d -> %d delivered frames",
            tile_index + 1, len(sampled_tiles), images.shape[0])

    images = torch.cat(image_chunks, dim=0)
    waveform = torch.cat(audio_chunks, dim=-1)
    std = torch.std(waveform, dim=[1, 2], keepdim=True) * 5.0
    std[std < 1.0] = 1.0
    waveform /= std
    delivered_frames = sum(
        frame_count - head_trim - tail_trim
        for _, head_trim, tail_trim, frame_count in sampled_tiles)
    if images.shape[0] != delivered_frames:
        raise RuntimeError(
            "h3_motion_context: assembled %d frames, planned %d"
            % (images.shape[0], delivered_frames))
    expected_samples = round(delivered_frames / FPS * sample_rate)
    if waveform.shape[-1] != expected_samples:
        raise RuntimeError(
            "h3_motion_context: assembled %d audio samples, planned %d"
            % (waveform.shape[-1], expected_samples))
    return (images, {"waveform": waveform, "sample_rate": sample_rate},
            delivered_frames)


class MiniMaxH3MultiPromptProvider(io.ComfyNode):
    """Encode a shared prompt plus one standalone prompt per tile."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3MultiPromptProvider",
            display_name="MiniMax H3 Multi-Prompt Provider",
            category="conditioning/minimax",
            description=(
                "Encode one standalone H3 prompt per tile, prepending the "
                "same global prompt to every tile."),
            inputs=[
                io.Clip.Input("clip"),
                io.String.Input(
                    "global_prompt", multiline=True, dynamic_prompts=True,
                    optional=True, default="",
                    tooltip="Text shared by every tile."),
                io.String.Input(
                    "tile_prompts", multiline=True, dynamic_prompts=True,
                    default="",
                    tooltip="One standalone prompt per tile, separated by |."),
            ],
            outputs=[io.Conditioning.Output(display_name="conditionings")],
        )

    @classmethod
    def execute(cls, clip, global_prompt, tile_prompts):
        global_prompt = global_prompt.strip()
        prompts = [prompt.strip() for prompt in tile_prompts.split("|")]
        if not prompts or all(not prompt for prompt in prompts):
            prompts = [""]

        encoded = []
        for prompt in prompts:
            full_prompt = "\n\n".join(
                part for part in (global_prompt, prompt) if part)
            encoded.append(clip.encode_from_tokens_scheduled(
                clip.tokenize(full_prompt)))
        return io.NodeOutput(encoded)


class MiniMaxH3LoopingSamplerLoadCheckpoint(io.ComfyNode):
    """Load the last tile saved by a looping sampler checkpoint."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3LoopingSamplerLoadCheckpoint",
            display_name="Load H3 Looping Checkpoint",
            category="conditioning/minimax",
            description=(
                "Recover the newest completed H3 tile after a sampler or "
                "decoder failure."),
            inputs=[io.String.Input(
                "checkpoint_prefix", default="h3_context/looping_checkpoint",
                tooltip=(
                    "The same prefix used by MiniMax H3 Looping Sampler. "
                    "The newest completed tile is loaded."))],
            outputs=[
                io.Latent.Output(display_name="latent"),
                io.Int.Output(display_name="tile_number"),
                io.String.Output(display_name="checkpoint_path"),
            ],
        )

    @classmethod
    def IS_CHANGED(cls, checkpoint_prefix):
        try:
            path, _ = _latest_tile_checkpoint(checkpoint_prefix)
            return "%s:%d" % (path, os.stat(path).st_mtime_ns)
        except (FileNotFoundError, OSError, ValueError):
            return float("NaN")

    @classmethod
    def execute(cls, checkpoint_prefix):
        path, tile_number = _latest_tile_checkpoint(checkpoint_prefix)
        latent, _, _ = _load_tile_checkpoint(checkpoint_prefix, tile_number)
        _LOG.info("h3_motion_context: loaded looping checkpoint tile %d from %s",
                  tile_number, path)
        return io.NodeOutput(latent, tile_number, path)


class MiniMaxH3LoopingSamplerRecover(io.ComfyNode):
    """Decode and assemble completed looping-sampler checkpoints."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3LoopingSamplerRecover",
            display_name="Recover H3 Looping Checkpoints",
            category="sampling/minimax",
            description=(
                "Decode numbered H3 looping checkpoints and rebuild the "
                "assembled video without resampling."),
            inputs=[
                io.Vae.Input("vae"),
                io.Vae.Input("audio_vae"),
                io.String.Input(
                    "checkpoint_prefix",
                    default="h3_context/looping_checkpoint",
                    tooltip="The prefix used by the looping sampler."),
                io.Int.Input("tiles", default=3, min=1, max=64),
                io.Combo.Input(
                    "context_frames", options=["22", "5", "39", "56"],
                    default="22",
                    tooltip=(
                        "Used for legacy checkpoints without trim metadata; "
                        "new checkpoints retain their actual head trim.")),
                io.Int.Input(
                    "settling_tail_frames", default=0, min=0, max=4096,
                    step=17,
                    tooltip=(
                        "Used for legacy checkpoints without trim metadata; "
                        "new checkpoints retain their actual settling trim.")),
                io.Combo.Input(
                    "decode_mode", options=["auto", "advanced"],
                    default="auto",
                    tooltip=(
                        "Auto uses H3's conservative 256 pixel spatial tile.")),
                io.Combo.Input(
                    "decode_tile_size",
                    options=[str(value) for value in DECODE_TILE_SIZES],
                    default="512",
                    tooltip=(
                        "Advanced H3 VAE spatial tile size in output pixels.")),
            ],
            outputs=[
                io.Image.Output(display_name="images"),
                io.Audio.Output(display_name="audio"),
                io.Latent.Output(display_name="last_tile_latent"),
                io.Int.Output(display_name="frame_count"),
            ],
        )

    @classmethod
    def execute(cls, vae, audio_vae, checkpoint_prefix, tiles,
                context_frames, settling_tail_frames=0, decode_mode="auto",
                decode_tile_size="512"):
        tiles = int(tiles)
        context_frames = int(context_frames)
        settling_tail_frames = int(settling_tail_frames)
        if settling_tail_frames < 0 or settling_tail_frames % 17:
            raise ValueError(
                "h3_motion_context: settling_tail_frames must be a "
                "non-negative multiple of 17")

        sampled_tiles = []
        for tile_index in range(tiles):
            sampled, metadata, path = _load_tile_checkpoint(
                checkpoint_prefix, tile_index + 1)
            parts = _streams_from_latent(sampled)
            if (len(parts) != 2 or parts[0].ndim != 5
                    or parts[1].ndim != 4):
                raise ValueError(
                    "h3_motion_context: checkpoint %d is not an H3 joint "
                    "AV latent" % (tile_index + 1))
            if parts[0].shape[0] != 1 or parts[1].shape[0] != 1:
                raise ValueError(
                    "h3_motion_context: recovery currently supports batch "
                    "size 1")
            frame_count = _pixel_frames(int(parts[0].shape[2]))
            head_trim = int(metadata.get(
                "head_trim", context_frames if tile_index else 0))
            tail_trim = int(metadata.get(
                "tail_trim",
                settling_tail_frames if tile_index < tiles - 1 else 0))
            if head_trim < 0 or tail_trim < 0:
                raise ValueError(
                    "h3_motion_context: checkpoint %d has negative trim "
                    "metadata" % (tile_index + 1))
            if head_trim + tail_trim >= frame_count:
                raise ValueError(
                    "h3_motion_context: checkpoint %d trims %d of %d "
                    "frames" % (tile_index + 1, head_trim + tail_trim,
                                frame_count))
            _LOG.info(
                "h3_motion_context: recovering tile %d/%d from %s, %d "
                "frames, head trim %d, settling trim %d",
                tile_index + 1, tiles, path, frame_count, head_trim,
                tail_trim)
            sampled_tiles.append((sampled, head_trim, tail_trim, frame_count))

        images, audio, delivered_frames = _decode_and_assemble(
            sampled_tiles, vae, audio_vae, decode_mode, decode_tile_size)
        return io.NodeOutput(
            images, audio, sampled_tiles[-1][0], delivered_frames)


class MiniMaxH3LoopingSampler(io.ComfyNode):
    """Sample H3 windows sequentially and carry their joint AV latent tail."""

    @classmethod
    def define_schema(cls):
        conditioning_template = io.Autogrow.TemplatePrefix(
            input=io.Conditioning.Input(
                "tile_conditioning",
                tooltip="Optional prompt/FL2VA endpoints for one tile."),
            prefix="tile_conditioning_", min=0, max=64)
        return io.Schema(
            node_id="MiniMaxH3LoopingSampler",
            display_name="MiniMax H3 Looping Sampler",
            category="sampling/minimax",
            description=(
                "Generate a long H3 clip as temporal tiles. Every later tile "
                "pins and discards the previous tile's joint video/audio "
                "latent tail."),
            inputs=[
                io.Model.Input("model"),
                io.Conditioning.Input(
                    "positive",
                    tooltip="Default conditioning. Its first anchor belongs "
                            "to tile 1 and its last anchor to the final tile."),
                io.Vae.Input("vae"),
                io.Vae.Input("audio_vae"),
                io.Sampler.Input("sampler"),
                io.Sigmas.Input("sigmas"),
                io.Latent.Input(
                    "latent",
                    tooltip="One empty H3 AV tile. Its legal 17k+5 frame "
                            "length and resolution define every tile."),
                io.Int.Input("tiles", default=3, min=1, max=64),
                io.Combo.Input("context_frames", options=["22", "5", "39", "56"], default="22"),
                io.Int.Input(
                    "settling_tail_frames", default=0, min=0, max=4096,
                    step=17,
                    tooltip=(
                        "For anchored intermediate tiles, remove this many "
                        "17-frame-grid frames from the endpoint and use the "
                        "earlier motion as the next tile's context. 0 keeps "
                        "the original behavior. The final tile is never "
                        "trimmed.")),
                io.Int.Input("seed", default=0, min=0,
                             max=0xffffffffffffffff,
                             control_after_generate=True),
                io.Combo.Input(
                    "decode_mode", options=["auto", "advanced"],
                    default="auto",
                    tooltip=(
                        "Auto uses H3's conservative 256 pixel spatial tile. "
                        "Advanced uses the selected tile size.")),
                io.Combo.Input(
                    "decode_tile_size",
                    options=[str(value) for value in DECODE_TILE_SIZES],
                    default="512",
                    tooltip=(
                        "Advanced H3 VAE spatial tile size in output pixels. "
                        "Temporal decoding remains on H3's native 17-frame "
                        "chunking.")),
                io.Conditioning.Input(
                    "prompt_conditionings",
                    optional=True,
                    tooltip=(
                        "Prompt list from MiniMax H3 Multi-Prompt Provider. "
                        "The final item repeats if fewer prompts than tiles "
                        "are supplied.")),
                io.Autogrow.Input(
                    "tile_latents",
                    display_name="Tile latents (group)",
                    template=io.Autogrow.TemplatePrefix(
                        input=io.Latent.Input(
                            "tile_latent",
                            tooltip="The AV latent shape for this tile."),
                        prefix="tile_latent_", min=0, max=64),
                    optional=True,
                    tooltip=(
                        "Optional per-tile H3 AV latents. Their lengths may "
                        "differ, but their spatial dimensions must match.")),
                io.Autogrow.Input(
                    "tile_conditionings",
                    display_name="Tile conditionings (group)",
                    template=conditioning_template,
                    optional=True,
                    tooltip="Overrides the default conditioning by tile. "
                            "Use stock H3 conditioning nodes so prompt image "
                            "tokens and FL2VA end anchors stay intact."),
                io.String.Input(
                    "checkpoint_prefix",
                    default="h3_context/looping_checkpoint",
                    optional=True,
                    tooltip=(
                        "Save each completed tile as an AV latent before "
                        "decoding. A recovery node can load the newest "
                        "checkpoint after a failure. Leave blank to disable.")),
            ],
            outputs=[
                io.Image.Output(display_name="images"),
                io.Audio.Output(display_name="audio"),
                io.Latent.Output(display_name="last_tile_latent"),
                io.Int.Output(display_name="frame_count"),
            ],
        )

    @classmethod
    def execute(cls, model, positive, vae, audio_vae, sampler, sigmas,
                latent, tiles, context_frames, seed,
                prompt_conditionings=None, tile_conditionings=None,
                tile_latents=None, settling_tail_frames=0,
                decode_mode="auto", decode_tile_size="512",
                checkpoint_prefix="h3_context/looping_checkpoint"):
        tiles = int(tiles)
        context_frames = int(context_frames)
        settling_tail_frames = int(settling_tail_frames)
        if settling_tail_frames < 0 or settling_tail_frames % 17:
            raise ValueError(
                "h3_motion_context: settling_tail_frames must be a "
                "non-negative multiple of 17")
        parts = _streams_from_latent(latent)
        if len(parts) != 2 or parts[0].ndim != 5 or parts[1].ndim != 4:
            raise ValueError(
                "h3_motion_context: latent is not an H3 joint AV tile")
        if parts[0].shape[0] != 1 or parts[1].shape[0] != 1:
            raise ValueError(
                "h3_motion_context: looping currently supports batch size 1")
        overrides = _autogrow_values(
            tile_conditionings, "tile_conditioning_")
        latent_overrides = _autogrow_values(tile_latents, "tile_latent_")
        prompt_conditionings = prompt_conditionings or []
        if any(index >= tiles for index in overrides):
            raise ValueError(
                "h3_motion_context: tile conditioning index exceeds the "
                "%d requested tiles" % tiles)
        if any(index >= tiles for index in latent_overrides):
            raise ValueError(
                "h3_motion_context: tile latent index exceeds the %d "
                "requested tiles" % tiles)

        targets = []
        frame_counts = []
        for tile_index in range(tiles):
            target = latent_overrides.get(tile_index, latent)
            target_parts = _streams_from_latent(target)
            if (len(target_parts) != 2 or target_parts[0].ndim != 5
                    or target_parts[1].ndim != 4):
                raise ValueError(
                    "h3_motion_context: tile %d latent is not an H3 joint "
                    "AV latent" % (tile_index + 1))
            if target_parts[0].shape[0] != 1 or target_parts[1].shape[0] != 1:
                raise ValueError(
                    "h3_motion_context: looping currently supports batch size 1")
            if (target_parts[0].shape[1] != parts[0].shape[1]
                    or target_parts[0].shape[-2:] != parts[0].shape[-2:]
                    or target_parts[1].shape[1:3] != parts[1].shape[1:3]):
                raise ValueError(
                    "h3_motion_context: tile %d latent spatial shape does "
                    "not match the first tile" % (tile_index + 1))
            targets.append(target)
            frame_counts.append(_pixel_frames(int(target_parts[0].shape[2])))

        if context_frames >= min(frame_counts):
            raise ValueError(
                "h3_motion_context: context_frames must be shorter than "
                "every tile (%d frames minimum)" % min(frame_counts))

        sampled_tiles = []
        previous = None
        for tile_index in range(tiles):
            comfy.model_management.throw_exception_if_processing_interrupted()
            tile_specific = tile_index in overrides
            if tile_specific:
                source = overrides[tile_index]
                tile_specific = True
            elif prompt_conditionings:
                source = prompt_conditionings[min(
                    tile_index, len(prompt_conditionings) - 1)]
                tile_specific = True
            else:
                source = positive
                tile_specific = False
            frame_count = frame_counts[tile_index]
            conditioning = _conditioning_for_tile(
                source, tile_index, tiles, frame_count, tile_specific)
            target = _copy_latent(targets[tile_index])
            head_trim = 0
            if previous is not None:
                conditioning, trim_frames, _, _ = MiniMaxH3MotionContext().apply(
                    conditioning=conditioning, vae=vae, latent=target,
                    context_length=str(context_frames),
                    audio_context_length=0, context_latent=previous, hold="pinned")
                head_trim = trim_frames
            tail_trim = 0
            has_end_anchor = (
                tile_index < tiles - 1 and tile_specific
                and _has_hard_end_anchor(source, frame_count))
            if has_end_anchor:
                if settling_tail_frames + context_frames >= frame_count:
                    raise ValueError(
                        "h3_motion_context: settling tail plus context must "
                        "be shorter than tile %d (%d frames)"
                        % (tile_index + 1, frame_count))
                tail_trim = settling_tail_frames
            tile_seed = (int(seed) + tile_index) & 0xffffffffffffffff
            _LOG.info(
                "h3_motion_context: sampling tile %d/%d, %d frames, head "
                "trim %d, settling trim %d, seed %d", tile_index + 1, tiles,
                frame_count, head_trim, tail_trim, tile_seed)
            sampled = _sample_tile(
                model, conditioning, sampler, sigmas, target, tile_seed)
            sampled = _copy_latent(sampled, device="cpu")
            if checkpoint_prefix:
                checkpoint_path = _save_tile_checkpoint(
                    sampled, checkpoint_prefix, tile_index + 1,
                    metadata={
                        "tiles": tiles,
                        "tile_number": tile_index + 1,
                        "frame_count": frame_count,
                        "head_trim": head_trim,
                        "tail_trim": tail_trim,
                        "context_frames": context_frames,
                    })
                _LOG.info(
                    "h3_motion_context: checkpointed completed tile %d/%d to %s",
                    tile_index + 1, tiles, checkpoint_path)
            previous = sampled
            if tail_trim:
                previous, video_steps, audio_steps = _slice_latent_prefix(
                    sampled, frame_count - tail_trim)
                _LOG.info(
                    "h3_motion_context: tile %d context prefix ends at %d "
                    "frames (video latent steps %d, audio latent steps %d)",
                    tile_index + 1, frame_count - tail_trim, video_steps,
                    audio_steps)
            sampled_tiles.append((sampled, head_trim, tail_trim, frame_count))

        images, audio, delivered_frames = _decode_and_assemble(
            sampled_tiles, vae, audio_vae, decode_mode, decode_tile_size)

        return io.NodeOutput(
            images, audio,
            sampled_tiles[-1][0], delivered_frames)
