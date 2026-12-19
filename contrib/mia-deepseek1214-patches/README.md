# Mia DeepSeek-1214 CUDA vision pieces fix

`0103-dsv41-0092-cuda-vision-pieces-finish-bind-and-span.patch` is the CUDA
analogue of Metal #7164 / #7173 for `TF_DSV41_PREFILL_PIECES=1`:

- Bind `GpuTarget.SlotVision` through CED `finishPrompt` (0096 staged rows
  in `begin`/`piece` but `finish` left `t.f.vision` null).
- Teach `kv/sched.pieceEnd` / `spanEnd` about image spans so adaptive
  `PREFILL_DECODE_ROWS` budgets cannot split a visual span.

Apply on top of Mia's `zig/patches-upstream` series after `0102` (base
TensorFold `83b5b7f1` + Mia 0001–0102), or port the hunks into ashhart
CUDA once native vision lands upstream.

Live symptom: native encoder logs `dsv41 vision (native): …` but
tool-schema / Hermes image turns reply "can't view" or garbled repeated
text while short no-tool prompts still partially see the photo.
