import html
import json
import os

import gradio as gr
from openai import OpenAI, RateLimitError

import agent
import storage

ENV_FILE = os.path.join(os.path.dirname(__file__), ".env")
if os.path.exists(ENV_FILE):
    for line in open(ENV_FILE, encoding="utf-8"):
        if "=" in line and not line.startswith("#"):
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())

HEADER = """# 💼 Job Hunt Agent
Шукає вакансії на **DOU** і **Remotive**, читає їх, оцінює, чи підходять вони вам, веде трекер відгуків
і власну базу знань. Усе зберігається між сесіями — праворуч видно, що агент про вас знає."""

EXAMPLES = [
    "Привіт! Я junior Python-розробник: 1 рік досвіду, Django, PostgreSQL. Шукаю роботу в Києві або віддалено.",
    "Знайди свіжі вакансії на DOU під мій профіль",
    "Розбери детально найкращу вакансію і збережи її",
    "Підготуй мене до співбесіди на збережену вакансію",
    "Я відгукнувся на вакансію №1",
]

STATUSES = {"found": "🔎 Знайдено", "applied": "📨 Відгук", "interview": "🗣️ Співбесіда",
            "offer": "🎉 Офер", "rejected": "❌ Відмова"}

TOOL_TITLES = {
    "get_profile": lambda a: "📂 Читаю ваш профіль",
    "update_profile": lambda a: "✏️ Оновлюю профіль",
    "search_jobs": lambda a: f"🔎 Шукаю вакансії: «{a.get('query', '')}» на {'Remotive' if a.get('source') == 'remotive' else 'DOU'}",
    "read_webpage": lambda a: f"🌐 Читаю сторінку {a.get('url', '')[:60]}",
    "save_job": lambda a: f"💾 Зберігаю вакансію «{a.get('title', '')}» ({a.get('match_score', '?')}%)",
    "update_job": lambda a: f"📌 Оновлюю вакансію №{a.get('job_id', '?')}",
    "delete_job": lambda a: f"🗑️ Видаляю вакансію №{a.get('job_id', '?')}",
    "save_note": lambda a: f"📚 Записую в базу знань: «{a.get('title', '')}»",
    "search_notes": lambda a: f"🧠 Шукаю в базі знань: «{a.get('query', '')}»",
}

CSS = """
.usage { font-size: 0.8em; opacity: 0.75; }
.panel details { border: 1px solid var(--border-color-primary); border-radius: 8px; padding: 6px 10px; margin-bottom: 6px; }
.panel summary { cursor: pointer; }
"""


def match_badge(score: int) -> str:
    return f"{'🟢' if score >= 70 else '🟡' if score >= 40 else '🔴'} {score}%"


def render_profile(uid: str) -> str:
    if not uid:
        return "_Введіть ім'я і напишіть агенту — профіль створиться автоматично._"
    u = storage.load(uid)
    p = u["profile"]
    skills = " ".join(f"`{s}`" for s in p["skills"]) or "—"
    return (f"### 👤 {html.escape(u['name'])}\n\n**Про себе:** {p['summary'] or '—'}\n\n"
            f"**Навички:** {skills}\n\n**Побажання:** {p['preferences'] or '—'}")


def render_jobs(uid: str) -> str:
    jobs = storage.load(uid)["jobs"] if uid else []
    if not jobs:
        return "_Вакансій ще немає. Попросіть: «Знайди вакансії на DOU»._"
    counts = " · ".join(f"{label} {sum(j['status'] == s for j in jobs)}" for s, label in STATUSES.items())
    order = list(STATUSES)
    cards = []
    for j in sorted(jobs, key=lambda j: (order.index(j["status"]), -j["match_score"])):
        details = [f"**Компанія:** {j['company']}", f"**Зарплата:** {j['salary'] or '—'} · **Де:** {j['location'] or '—'}",
                   f"**Оцінка:** {j['match_notes']}", f"**Вимоги:** {j['summary']}"]
        if j["notes"]:
            details.append(f"**Нотатки:** {j['notes']}")
        details.append(f"[Відкрити вакансію ↗]({j['url']})")
        cards.append(f"<details><summary><b>№{j['id']} {html.escape(j['title'])}</b> · {match_badge(j['match_score'])} · "
                     f"{STATUSES[j['status']]}</summary>\n\n" + "\n\n".join(details) + "\n\n</details>")
    return counts + "\n\n" + "\n".join(cards)


def render_notes(uid: str) -> str:
    notes = storage.load(uid)["notes"] if uid else []
    if not notes:
        return "_Тут агент зберігає те, що дізнався: факти про компанії, питання до співбесід, навички, яких бракує._"
    return "\n".join(f"<details><summary><b>{html.escape(n['title'])}</b> · {n['added']}</summary>\n\n{n['text']}\n\n"
                     f"_Джерело: {n['source'] or 'розмова'}_\n\n</details>" for n in reversed(notes))


def panels(uid: str):
    return render_profile(uid), render_jobs(uid), render_notes(uid)


def render_usage(turn: dict, session: dict, provider: str) -> str:
    n = lambda x: f"{x:,}".replace(",", " ")
    fmt = lambda u: f"{u['requests']} запит(ів), {n(u['input_tokens'] + u['output_tokens'])} токенів"
    limits = ("[ліміти в AI Studio](https://aistudio.google.com/usage)" if provider == "Gemini"
              else "[баланс у консолі xAI](https://console.x.ai)")
    return f"📊 Цей хід: {fmt(turn)} · сесія: {fmt(session)} · залишок лімітів: {limits}"


def open_profile(name: str):
    if not name.strip():
        raise gr.Error("Введіть ім'я")
    uid = storage.user_id(name)
    user = storage.load(uid)
    user["name"] = name.strip()
    storage.save(uid, user)
    return (uid, agent.new_conversation(), [], *panels(uid), agent.new_usage(), name.strip())


def restore(saved_name: str):
    if not saved_name:
        return ("", "", [], [], *panels(""), agent.new_usage(), "")
    return (saved_name, *open_profile(saved_name))


def respond(user_text, chat, llm_messages, uid, name, provider, api_key, model, session_usage):
    # fields inside the collapsed settings accordion arrive as None until it is opened
    provider = provider or "Gemini"
    model = model or agent.PROVIDERS[provider]["model"]
    api_key = (api_key or "").strip() or os.environ.get(f"{provider.upper()}_API_KEY", "")
    problem = ("Напишіть повідомлення" if not user_text.strip() else
               "Спершу введіть своє ім'я вгорі" if not uid and not name.strip() else
               "Потрібен API-ключ: відкрийте «⚙️ Налаштування LLM» внизу" if not api_key else None)
    if problem:
        gr.Warning(problem)
        return
    if not uid:
        uid, llm_messages, chat, *_ = open_profile(name)
    # free tiers allow only a few requests per minute; the SDK waits and retries on 429
    client = OpenAI(api_key=api_key, base_url=agent.PROVIDERS[provider]["base_url"], max_retries=5)
    turn_usage = agent.new_usage()

    def update():
        session = {k: session_usage[k] + turn_usage[k] for k in turn_usage}
        return ("", chat, llm_messages, uid, *panels(uid), render_usage(turn_usage, session, provider), session,
                storage.load(uid)["name"])

    llm_messages.append({"role": "user", "content": user_text})
    chat = chat + [{"role": "user", "content": user_text}]
    yield update()

    try:
        for event in agent.run(client, model, llm_messages, uid, agent.PROVIDERS[provider]["extra"], turn_usage):
            if event[0] == "tool_start":
                _, tool, args = event
                chat.append({"role": "assistant", "content": f"args: `{json.dumps(args, ensure_ascii=False)}`",
                             "metadata": {"title": TOOL_TITLES.get(tool, lambda a: f"🔧 {tool}")(args),
                                          "status": "pending"}})
            elif event[0] == "tool":
                _, tool, args, result = event
                chat[-1]["content"] += f"\n\nresult: `{json.dumps(result, ensure_ascii=False)[:500]}`"
                chat[-1]["metadata"]["status"] = "done"
            else:
                chat.append({"role": "assistant", "content": event[1]})
            yield update()
    except RateLimitError:
        chat.append({"role": "assistant", "content": "⚠️ Вичерпано ліміт безкоштовного API на хвилину або день. "
                                                     "Зачекайте хвилину й напишіть ще раз."})
        yield update()
    except Exception as e:
        chat.append({"role": "assistant", "content": f"⚠️ Помилка API: {e}"})
        yield update()


def new_chat():
    return agent.new_conversation(), []


with gr.Blocks(title="Job Hunt Agent") as demo:
    uid = gr.State("")
    llm_messages = gr.State([])
    session_usage = gr.State(agent.new_usage())
    # without a fixed secret Gradio re-keys on every restart and the stored name can no longer be decrypted
    saved_name = gr.BrowserState("", storage_key="job_hunt_agent_name", secret="job-hunt-agent")

    with gr.Row(equal_height=True):
        with gr.Column(scale=3):
            gr.Markdown(HEADER)
        with gr.Column(scale=2):
            with gr.Row(equal_height=True):
                name = gr.Textbox(placeholder="Ваше ім'я, напр. Іван Петренко", show_label=False, scale=3, container=False)
                open_btn = gr.Button("Відкрити профіль", scale=1)

    with gr.Row():
        with gr.Column(scale=3):
            chatbot = gr.Chatbot(height=540, show_label=False, layout="bubble",
                                 placeholder="### 👋 Розкажіть про себе й про роботу, яку шукаєте\n"
                                             "Агент збереже ваш профіль, знайде вакансії й оцінить, наскільки вони вам підходять.")
            with gr.Row(equal_height=True):
                msg = gr.Textbox(placeholder="Напишіть повідомлення…", show_label=False, scale=8, autofocus=True,
                                 container=False)
                send_btn = gr.Button("Надіслати", variant="primary", scale=1, min_width=110)
            gr.Examples(EXAMPLES, inputs=msg, label="Приклади запитів")
            with gr.Row():
                usage_info = gr.Markdown(render_usage(agent.new_usage(), agent.new_usage(), "Gemini"),
                                         elem_classes="usage")
                new_chat_btn = gr.Button("🧹 Нова розмова", size="sm", scale=0, min_width=140)
        with gr.Column(scale=2):
            with gr.Tabs():
                with gr.Tab("👤 Профіль"):
                    profile_md = gr.Markdown(render_profile(""), elem_classes="panel")
                with gr.Tab("💼 Вакансії"):
                    jobs_md = gr.Markdown(render_jobs(""), elem_classes="panel")
                with gr.Tab("📚 База знань"):
                    notes_md = gr.Markdown(render_notes(""), elem_classes="panel")

    with gr.Accordion("⚙️ Налаштування LLM", open=False):
        with gr.Row():
            provider = gr.Dropdown(list(agent.PROVIDERS), value="Gemini", label="Провайдер", scale=1)
            api_key = gr.Textbox(label="API-ключ", type="password", scale=2,
                                 placeholder="✓ ключ уже є на сервері" if os.environ.get("GEMINI_API_KEY")
                                 else "Безкоштовний ключ: aistudio.google.com/apikey")
            model = gr.Textbox(value=agent.PROVIDERS["Gemini"]["model"], label="Модель", scale=1)

    profile_outputs = [uid, llm_messages, chatbot, profile_md, jobs_md, notes_md, session_usage, saved_name]
    chat_inputs = [msg, chatbot, llm_messages, uid, name, provider, api_key, model, session_usage]
    chat_outputs = [msg, chatbot, llm_messages, uid, profile_md, jobs_md, notes_md, usage_info, session_usage,
                    saved_name]

    demo.load(restore, saved_name, [name] + profile_outputs)
    open_btn.click(open_profile, name, profile_outputs)
    name.submit(open_profile, name, profile_outputs)
    msg.submit(respond, chat_inputs, chat_outputs)
    send_btn.click(respond, chat_inputs, chat_outputs)
    new_chat_btn.click(new_chat, None, [llm_messages, chatbot])
    provider.change(lambda p: agent.PROVIDERS[p]["model"], provider, model)

if __name__ == "__main__":
    # hosting platforms (Render) pass the port in $PORT and need the app on 0.0.0.0
    demo.launch(server_name=os.environ.get("HOST", "127.0.0.1"), server_port=int(os.environ.get("PORT", 7860)),
                theme=gr.themes.Soft(primary_hue="indigo", secondary_hue="slate"), css=CSS)
