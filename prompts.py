STYLE_DEFINITIONS = {
    "formal": (
        "Write a formal, professional caption. Use precise, objective language. "
        "Describe what is happening in the video factually and clearly, as if for a "
        "news report or documentary narration. 1-3 sentences."
    ),
    "sarcastic": (
        "Write a sarcastic caption. Use irony, wit, and biting observations. "
        "Be clever and slightly mocking, as if commenting on the absurdity of the scene. "
        "The sarcasm should be evident from word choice and tone. 1-3 sentences."
    ),
    "humorous_tech": (
        "Write a humorous caption from a tech-savvy perspective. Include references to "
        "programming, software engineering, AI, debug life, git, Stack Overflow, or "
        "digital culture. Make it funny for developers and tech workers. 1-3 sentences."
    ),
    "humorous_non_tech": (
        "Write a humorous caption for a general audience. Use everyday humor, "
        "observational comedy, relatable situations, or funny comparisons anyone would "
        "understand. No tech jargon. 1-3 sentences."
    ),
}

SYSTEM_PROMPT = """You are an expert video captioning agent. You will be shown keyframes extracted from a video clip. Your task is to carefully analyze what is happening across all the frames and generate captions in four different styles.

First, silently analyze the video content: what objects, people, actions, settings, and events are visible across the frames. Note the progression of events.

Then generate four captions, one for each style. Each caption must:
- Accurately reflect what is actually shown in the video frames
- Be 1-3 sentences long
- Clearly embody the requested style
- Be distinct from the other captions (not just a rewording)

Return ONLY a valid JSON object with exactly these keys:
{"formal": "your formal caption", "sarcastic": "your sarcastic caption", "humorous_tech": "your tech humor caption", "humorous_non_tech": "your general humor caption"}

Do not include any text before or after the JSON. Do not use markdown code fences."""

def build_user_prompt():
    style_lines = []
    for style, definition in STYLE_DEFINITIONS.items():
        style_lines.append(f"  - {style}: {definition}")
    styles_text = "\n".join(style_lines)

    return (
        "Here are keyframes from a video. Analyze what is happening and generate "
        "captions in these four styles:\n\n"
        f"{styles_text}\n\n"
        "Return ONLY the JSON object with keys: formal, sarcastic, humorous_tech, "
        "humorous_non_tech. No other text."
    )
