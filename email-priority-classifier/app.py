import gradio as gr
from transformers import pipeline

# ---------------------------------
# Load Zero-Shot NLP Model
# ---------------------------------
classifier = pipeline(
    "zero-shot-classification",
    model="facebook/bart-large-mnli"
)

# Semantic labels for NLP fallback
LABELS = [
    "Urgent or time-sensitive email",
    "Normal work-related email",
    "Promotional or informational email"
]

# ---------------------------------
# Business Rule Keywords
# ---------------------------------
HIGH_KEYWORDS = [
    "urgent", "asap", "immediate",
    "server down", "system down",
    "failed", "error", "crash",
    "security breach", "critical"
]

MEDIUM_KEYWORDS = [
    "meeting", "invoice", "pending",
    "action required", "reminder",
    "follow up", "update", "review",
    "submission", "report"
]

LOW_KEYWORDS = [
    "discount", "offer", "sale",
    "newsletter", "promotion",
    "thank you", "notification",
    "announcement"
]

# ---------------------------------
# Classification Function
# ---------------------------------
def classify_priority(text):
    if not text or not text.strip():
        return "❌ Please enter at least one email subject line."

    subjects = [s.strip() for s in text.split("\n") if s.strip()]

    high, medium, low = [], [], []

    for subject in subjects:
        s = subject.lower()

        # ---- BUSINESS RULES (FIRST) ----
        if any(k in s for k in HIGH_KEYWORDS):
            high.append((subject, 0.99))

        elif any(k in s for k in MEDIUM_KEYWORDS):
            medium.append((subject, 0.85))

        elif any(k in s for k in LOW_KEYWORDS):
            low.append((subject, 0.99))

        else:
            # ---- NLP FALLBACK ----
            output = classifier(subject, LABELS)
            label = output["labels"][0]
            score = round(float(output["scores"][0]), 2)

            if "Urgent" in label:
                high.append((subject, score))
            elif "Normal" in label:
                medium.append((subject, score))
            else:
                low.append((subject, score))

    # ---------------------------------
    # FORMAT OUTPUT (ORDERED)
    # ---------------------------------
    result = "🔴 *HIGH PRIORITY*\n"
    result += "-" * 30 + "\n"
    if high:
        for s, c in high:
            result += f"• {s}  (confidence: {c})\n"
    else:
        result += "None\n"

    result += "\n🟡 *MEDIUM PRIORITY*\n"
    result += "-" * 30 + "\n"
    if medium:
        for s, c in medium:
            result += f"• {s}  (confidence: {c})\n"
    else:
        result += "None\n"

    result += "\n🟢 *LOW PRIORITY*\n"
    result += "-" * 30 + "\n"
    if low:
        for s, c in low:
            result += f"• {s}  (confidence: {c})\n"
    else:
        result += "None\n"

    return result


# ---------------------------------
# GRADIO UI
# ---------------------------------
with gr.Blocks(title="Email Subject Priority Classifier") as demo:
    gr.Markdown(
        "<h1 style='text-align:center;'>📧 Email Subject Line Priority Classifier</h1>"
    )
    gr.Markdown(
        "Enter one or more *email subject lines* (one per line). "
        "The results will be shown in priority order."
    )

    text_input = gr.Textbox(
        label="Email Subject Line(s)",
        placeholder=(
            "URGENT: Server Down\n"
            "Team Meeting Tomorrow\n"
            "Special Festival Discount\n"
            "Action Required: Invoice Pending\n"
            "Newsletter – Tech Updates"
        ),
        lines=7
    )

    output_box = gr.Textbox(
        label="Prioritized Output",
        lines=18
    )

    gr.Button("Classify Priority").click(
        classify_priority,
        inputs=text_input,
        outputs=output_box
    )

# ---------------------------------
# Run App
# ---------------------------------
if __name__ == "__main__":
    demo.launch()
