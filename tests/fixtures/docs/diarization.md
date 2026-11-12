# Speaker Diarization

Diarization recognizes speaker changes and assigns a speaker number to each word in the transcript.

## Enable Feature

Set `diarize=true`. Each word gets a `speaker` field (0, 1, 2...). Works on mono audio where all
speakers share one channel, for pre-recorded and streaming audio.

## Results

The response contains `speaker` and `speaker_confidence` for every word.
