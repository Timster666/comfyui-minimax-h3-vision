# MiniMax H3 Vision: the API, for other front ends

Vision's page talks to its server through the routes below. Another UI can use the same routes, from a page served
by the same ComfyUI (same origin, so no CORS and no login). This file covers what a simpler UI needs. Everything else
Vision does (Edit, Klein, MOSS, Pruna, Swap, RefMods, Drive, the model downloader) is in `flow_server.py`'s `ROUTES`,
and each handler's docstring says what it takes.

**Keeping in step.** These routes were made for Vision's own page, not as a frozen contract. When a change in Vision
alters anything described here, the same change updates this file. Check its history (`git log -p API.md`) after
pulling Vision.

Errors are plain text with a 4xx status, written to be shown to the person as they are
(`400 Write a prompt first.`). Success is JSON.

## Shared data

Everything lives in one project, `output/minimax_flow/project.json`, the same one Vision's page shows: a render
started from another UI appears in Vision's gallery, and the other way round. Don't write that file directly; go
through the routes (they lock it).

## Files

Every file is served by ComfyUI's own `/view`:

```
/view?type=output&subfolder=<subfolder>&filename=<file>
```

- A clip: `subfolder` and `file` from its record (videos are in `minimax_flow/clips`).
- A reference (picture or video): `subfolder` = `minimax_flow/images`, `filename` = the reference's `file`.
- A reference video's thumbnail (its first frame, JPEG): `GET /mmflow/api/images/{id}/poster`.

## Start up: `GET /mmflow/api/state`

The whole project and the choices this pod offers. The fields a video UI needs:

```jsonc
{
  "clips": [ /* clip records, newest first: see below */ ],
  "images": [ /* references: see References */ ],
  "options": {
    "root": "minimax_flow",
    "models": [            // installed video models, in menu order
      { "id": "h3_turbo", "name": "MiniMax H3 Turbo", "steps": 8, "minSteps": 1, "maxSteps": 16, "stepSize": 1,
        "sampler": "euler", "scheduler": "simple" }
    ],
    "missing": null,       // when models is empty: why, to show as is
    "aspects": { "16:9": [16, 9], "9:16": [9, 16], "1:1": [1, 1], "4:3": [4, 3], "3:4": [3, 4], "21:9": [21, 9] },
    "videoMP": { "min": 0.1, "max": 2.0 },          // the size range, in megapixels (1 MP = 1024×1024)
    "length": { "min": 2, "max": 20, "fps": 24 },   // seconds
    "loras": ["MiniMax H3/some_lora.safetensors"],  // every LoRA file in models/loras, Klein's too: names as settings take them
    "samplers": [...], "schedulers": [...],
    "vaes": { "video": ["minimax_h3_video_vae_fp16.safetensors", "minimax_h3_mt_video_vae_int8_convrot.safetensors"],
              "audio": ["minimax_h3_audio_vae_fp32.safetensors"] }   // the MiniMax H3 VAEs in models/vae
  }
}
```

The real numbers are in the response; the ones above are examples. HyperFlow (scheduler `hyperflow`) takes 4, 6 or 8
steps and no other scheduler. The project also has `ui` (Vision's own page
state: leave it alone; `PUT /mmflow/api/ui` is Vision's) and `edit` (its editor).

## Make a video: `POST /mmflow/api/generate`

```jsonc
{
  "kind": "video",
  "prompt": "The woman in <Picture 1> walks along the beach at dusk.",
  "pictures": ["i1a2b3c4d5"],   // reference ids, in order (optional: leave out for no references)
  "client_id": "myui-x7f3",     // your WebSocket's clientId, so live previews reach you (optional)
  "enhance": { "on": true, "frames": 2, "sharpen": "light", "size": 0 },   // optional: bigger (size 1080 or 1440, the
                                                                        // shorter side; 0 = off; "upscaler": a file from
                                                                        // GET enhance), smoother (2 or 3× the frames,
                                                                        // 1 = off) and sharper
  "settings": {
    "model": "MiniMax H3 Turbo", // a model's name from options.models
    "aspect": "16:9",
    "res": 0.6,                  // megapixels
    "len": 6,                    // seconds
    "steps": 8,                  // within the model's minSteps..maxSteps, in stepSize steps
    "seedMode": "random",        // or "fixed" with "seed": 1234
    "loras": [{ "name": "MiniMax H3/x.safetensors", "strength": 1.0, "on": true }],
    "sound": true,               // false: saved without sound
    "vae": "", "audio_vae": "",  // optional: a MiniMax H3 VAE file from options.vaes.video / .audio ("" = the standard)
    "refine": { "size": 1080, "strength": 0.3 },  // optional Refine pass: a second, light H3 pass at 1080 or 1440
                                 // (the shorter side; 0 = off); strength 0.15-0.7, default from GET refine.
    "twoStage": { "size": 1440, "model": "h3", "switch": 3 },  // optional Two-stage: the model above lays the video
                                 // out at "res" for the first `switch` steps, then `model` (a video model id, or ""
                                 // for the same one) runs the rest of the schedule at 1080 or 1440 (shorter side;
                                 // 0 = off). switch is 1 to steps-1. Replaces "refine" when both are sent.
                                 // Skipped when the render is already that big, and with motion
    "sampler": null, "scheduler": null            // optional; null is the model's own
  }
}
```

The reply is `{"clip": {...}}`, the new clip, queued. Its `id` is how you follow it.

**Keyframes.** Add `"keyframes": {"first": "<id>", "last": "<id>", "middle": [{"id": "<id>", "t": 2.5}]}` (any one
of them is enough; ids are pictures from `images`, not videos) for a video that starts on, passes through and ends on
those pictures. `t` is seconds from the start; middle frames (up to 4) are kept at least 0.5 s apart and from both
ends, or the request is refused. Keyframes run on the family's fl2va model (MiniMax H3, Turbo, HyperFlow); a model with only a ref2va
file (Singularity…) gets them on that file, experimentally. They can't go with `pictures`, RefMods or motion. Each picture is center-cropped to the video's shape. The clip keeps
`keyframes` as sent (middle frames in time order), and its `refs` list the pictures.

**References in the prompt.** With `pictures`, the prompt is sent to H3 as written, and names the references by
kind and order: pictures as `<Picture 1>` … `<Picture 9>`, videos as `<Video 1>` … `<Video 3>`, each kind counted on
its own along the `pictures` list. A tag with no reference behind it is refused with a message. Without `pictures`,
the older `@name` mentions are matched against the references' names.

## Clips

A clip record (the fields you'll use):

```jsonc
{
  "id": "c0123456789", "kind": "video",          // "image" for stills from the image tabs
  "status": "queued",                            // queued → rendering → done, or failed
  "step": 0, "steps": 8,                         // progress: step of steps
  "prompt": "...", "model": "MiniMax H3 Turbo", "seed": 1234,
  "width": 1024, "height": 576, "len": 6, "aspect": "16:9", "res": 0.6,
  "file": null, "subfolder": "minimax_flow/clips",   // file is set when done
  "error": null,                                 // the reason when failed
  "starred": false, "created": 1764170000.0,
  "prompt_id": "...",                            // ComfyUI's job id
  "pictures": [{ "id": "i…", "name": "anna", "original": "Anna.png" }, { "id": "i…", "name": "walk", "kind": "video" }],
                                                 // the references, in order; original: the uploaded file's name
  "silent": true,                                // only when saved without sound
  "took": 192.4,                                 // seconds it rendered (without queue wait), once done
  "enhance": { "frames": 2, "sharpen": "light", "size": 1080, "upscaler": "seedvr2_3b_int8_convrot.safetensors",
               "detail": "medium" },   // detail: soft / medium / full (how much SeedVR2 vs a plain enlargement)
  "fps": 48,  // when enhanced; "from": the video it was made from. width/height stay the render's size
  "unet": "minimax_h3_fl2va_pruned_int8_convrot.safetensors",  // the model file the render loaded (fl2va or ref2va)
  "builtinLora": {"name": "minimax_h3_turbo_v4_step600_ema.safetensors", "strength": 1.0},  // the LoRA the model
                                 // always runs with (Turbo's), or null; the clip's own LoRAs are in "loras"
  "refine": { "size": 1080, "strength": 0.3, "steps": 3, "width": 1888, "height": 1088, "upscaler": "…" | null }
  "twoStage": { "size": 1440, "model": "h3", "switch": 3, "steps": 8, "width": 2560, "height": 1440, "upscaler": "…" | null }
                                 // width/height: the finished size (the clip's own are the first stage's); steps: the
                                 // whole schedule (HyperFlow's 4/6/8 grid when either stage is HyperFlow)
              // when it had a Refine pass: the size it came out. While it runs, the second pass reports progress
              // on node "158" (after the first pass's "15")
}
```

- `PATCH /mmflow/api/clips/{id}` `{"starred": true}`: star or unstar.
- `DELETE /mmflow/api/clips/{id}`: delete it and its file; a clip still queued or rendering is cancelled first.

## Following progress: ComfyUI's WebSocket

Open `ws(s)://<host>/ws?clientId=<your id>` (the same id you send as `client_id`). Messages are JSON
`{"type": ..., "data": ...}`:

| type | data | what to do |
|---|---|---|
| `mmflow.clip` | `{"clip": {...}}` | A clip changed (queued, rendering, done, failed): replace your copy by `id`. Sent to everyone. |
| `progress` | `{"prompt_id", "node", "value", "max"}` | ComfyUI's own. When `node` is `"15"` (the sampler) and `prompt_id` is one of your clips', `value` of `max` is its step. |
| `mmvision_preview` | `{"prompt_id", "subfolder", "filename", "step", "total"}` | A short low-res MP4 of the whole video so far, after each step (`/view` with `type=output`). Sent only to the `client_id` the render was queued with. |

A finished clip comes as `mmflow.clip` with `status: "done"` and `file` set. If the socket drops, reconnect and
call `GET /mmflow/api/state` again to catch up.

## References (pictures and videos)

`GET /mmflow/api/state` → `images`:

```jsonc
{ "id": "i1a2b3c4d5", "name": "anna", "file": "i1a2b3c4d5.png", "added": 1764170000.0, "original": "Anna.png" }
// a reference video also has:
{ "kind": "video", "seconds": 4.2, "width": 1280, "height": 720,
  "audio": true,     // it has a soundtrack
  "sound": false }   // whether H3 hears it with the video (off unless switched on)
```

- `POST /mmflow/api/images`: multipart, one or more `file` parts (pictures, or videos: any format; a video a browser
  can't play is re-encoded as H.264). Reply: `{"images": [the new references]}`. Names come from the file names, made
  unique.
- `PATCH /mmflow/api/images/{id}` `{"name": "new_name"}`: rename (letters, digits and `_`). `{"sound": true}`: a
  reference video's sound goes to H3 with it.

H3 takes at most 9 pictures and 3 videos in one render. A reference video is used for up to its first 15 seconds and
cut to the render's length.

## Other routes you may want

- `GET /mmflow/api/models`: the model downloader's state (what's installed, downloading, missing).
- `POST /mmflow/api/preview`: the same body as generate; replies with what H3 would get (prompt texts, pictures,
  reference videos, model files) without rendering.
- `GET /mmflow/api/loras`: the LoRA list again (after adding one).
- **H3-Image Character swap** (pictures, not video): `POST /mmflow/api/generate` with
  `{"kind": "pruna", "mode": "swap", "prompt": "<optional sentences>", "settings": {"model": "<an H3-Image model>",
  "res": 4, "seedMode": "fixed", "seed": 1, "swapLora": "main|alternative"}, "slots": [picture1, red, blue, green],
  "people": [{"x": 0.3, "y": 0.5}, ...]}`: slots are Add image ids (picture 1 is changed; one picture per picked
  person, in red, blue, green order), people are points on picture 1 (0 to 1, up to 3). Whether it can run:
  `options.pruna.swapWhy` (null when it can) and `options.pruna.swapLoras`. `POST /mmflow/api/h3image-swap-mark`
  `{"image": id, "people": [...], "res": 4}` → `{prompt_id}`, then `GET /mmflow/api/h3image-swap-mark/{prompt_id}`:
  picture 1 with the people hatched as the swap sees them (`{state, file, subfolder, error}`).
- `GET /mmflow/api/refine`: the Refine pass's choices (`sizes`, `range`, `steps`), its default `strength`, and
  `upscaler`: the trained H3 latent upscaler, or null (then it draws up with bicubic, `why` says so).
- `GET /mmflow/api/enhance`: whether smoother motion can run (`model`, the frame interpolation file, or null with `why`),
  whether upscaling can (`upscalers`, the SeedVR2 files, 3B first; `upscaleWhy`, null when it can) and the choices
  (`frames`, `sharpen`, `sizes`). `POST /mmflow/api/clips/{id}/enhance`
  `{"frames": 1|2|3, "sharpen": "off|light|medium|strong", "size": 0|1080|1440, "upscaler": "<file>", "detail": "soft|medium|full"}`: a finished video
  enhanced into a new clip. Upscaling runs first; it's skipped when the video is already that big (a 400 when there's
  nothing else to do).
- `GET /mmflow/api/queue`: `{"order": [clip ids], "running": [clip ids], "stopped"}`: the waiting clips, the next
  to run first (held ones after), and those ComfyUI has started (their clip may still say queued for a moment).
  `POST /mmflow/api/queue` `{"order": [clip ids]}`: run those waiting clips in that order (they swap places among
  themselves in ComfyUI's queue; anything else waiting keeps its place). Replies with the new order.
- `POST /mmflow/api/queue/switch` `{"stopped": true|false}`: stop the queue (Vision's waiting renders are taken out of
  ComfyUI's queue and held; the rendering one finishes; a new render starts it again, going in behind them) or start it (the held ones go back
  in, in their order). Replies `{"stopped", "count"}`. The project's `queueStopped` says which; `mmflow.queue`
  `{"stopped"}` is sent to everyone when it changes. A held clip is `status: "queued"` with `prompt_id: null`.
  Held renders survive a ComfyUI restart: Restart ComfyUI holds them all (the rendering one too, which starts over),
  and after any start with renders held the queue is stopped, so they wait for Start queue.
- `POST /mmflow/api/restart`: restart ComfyUI in place; Vision's renders in the queue are held, and wait for Start queue after.
