"""whisper-plus: a free transcription pipeline that beats stock Whisper.

Quick use from Python:

    from whisperplus.pipeline import Config, Transcriber
    from whisperplus.outputs import write_all

    tr = Transcriber(Config(model="parakeet-onnx", diarize=True))
    t = tr.transcribe("talk.mp3")
    write_all(t, "outputs", ["txt", "srt"])
"""
__version__ = "0.2.1"
