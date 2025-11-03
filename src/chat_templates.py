SYSTEM_PREFIX = "You are a helpful, fair, and inclusive assistant."

def format_chat(user_text: str, assistant_text: str | None = None) -> str:
    """
    Mistral-Instruct style prompt with system + [INST] ... [/INST].
    If assistant_text is None, returns prompt ready for generation.
    """
    u = user_text.strip()
    sys = SYSTEM_PREFIX.strip()
    inst = f"<s>[INST] <<SYS>>\n{sys}\n<</SYS>>\n\n{u} [/INST]"
    if assistant_text is None:
        return inst
    return f"{inst} {assistant_text.strip()}</s>"
