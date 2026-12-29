# A script that captions itself

The narration, captions and the jolt in the line all come from [script.txt](script.txt). The picture reads the word times, so a new script or a different voice moves the edit with it. The script is a placeholder.

From the root of a checkout, in the [Studio Python environment](../../README.md#rendering-locally):

```sh
python -m pip install kokoro-onnx onnx
python skills/cinetic-studio/scripts/narrate.py setup
python skills/cinetic-studio/scripts/narrate.py speak examples/voiceover/script.txt out/take-1
python examples/voiceover/film.py out/take-1 out/voiceover.mp4 --font fonts/Medium.ttf
```

Supply your own regular or medium sans. Add `--portrait` for a vertical film, or `--still 17.4` with a `.png` path to check one frame. `out/take-1/voice.srt` is ready to upload with the movie.

Change the word in `CUE` to move the jolt. More voices and pronunciation fixes are in [the working commands](../../skills/cinetic-studio/references/tools.md#speak-a-script-and-caption-it).
