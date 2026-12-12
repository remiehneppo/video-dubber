"""Resolve Studio preferences identically for preview, render and reuse."""
import re


def inference_text(text, speech):
    return f"{speech.get('emotion', '')} {text}".strip()


def audio_settings(speech, default_voice):
    return (speech.get("voice") or default_voice, speech.get("emotion", ""), speech.get("phoneme_dict", {}))


def resolve_speech(cue, override, defaults, domain_terms):
    speech = dict(override.get("speech", {}))
    speaker = speech.get("speaker") or cue.get("speaker_id")
    if speaker:
        speech["speaker"] = speaker
        voice = defaults.get("speakers", {}).get(speaker)
        if voice and not speech.get("voice"):
            speech["voice"] = voice
    text = override.get("spoken_text", cue.get("spoken_text", cue.get("translated_text", ""))) or ""
    inherited = {
        k: v for k, v in {**domain_terms, **defaults.get("phoneme_dict", {})}.items()
        if re.search(r"(?<!\w)" + re.escape(k) + r"(?!\w)", text)
    }
    if inherited:
        speech["phoneme_dict"] = {**inherited, **speech.get("phoneme_dict", {})}
    return speech
