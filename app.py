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

DESCRIPTION = """# 💼 Job Hunt Agent: асистент пошуку роботи
Агент шукає вакансії (**DOU** — український IT-ринок, **Remotive** — віддалена робота), читає сторінки вакансій
і компаній, оцінює, наскільки вакансія підходить під ваш профіль, і веде **трекер відгуків** та власну
**базу знань** (нотатки про компанії, питання на співбесідах, навички, яких бракує; пошук за ембедінгами).
Усе зберігається між сесіями. Справа видно, як агент змінює ваші дані.
Почніть, наприклад, з: *«Привіт, я junior Python-розробник, шукаю роботу»*."""

STATUS_ICON = {"found": "🔎 знайдено", "applied": "📨 відгук", "interview": "🗣️ співбесіда",
               "offer": "🎉 офер", "rejected": "❌ відмова"}


def render_user(uid: str) -> str:
    if not uid:
        return "_Профіль ще не відкрито._"
    u = storage.load(uid)
    p = u["profile"]
    lines = [f"### 👤 {u['name']}", f"**Про себе:** {p['summary'] or '—'}",
             f"**Навички:** {', '.join(p['skills']) or '—'}", f"**Побажання:** {p['preferences'] or '—'}",
             "", "#### Вакансії"]
    if u["jobs"]:
        lines += ["| # | Вакансія | Збіг | Статус |", "|---|---|---|---|"]
        for j in u["jobs"]:
            lines.append(f"| {j['id']} | [{j['title']}]({j['url']}) — {j['company']} | {j['match_score']}% | "
                         f"{STATUS_ICON[j['status']]} |")
    else:
        lines.append("—")
    lines += ["", "#### 📚 База знань агента"]
    lines += [f"- **{n['title']}** — {n['text'][:120]}{'…' if len(n['text']) > 120 else ''}"
              for n in u["notes"]] or ["—"]
    return "\n".join(lines)


def render_usage(turn: dict, session: dict, provider: str) -> str:
    n = lambda x: f"{x:,}".replace(",", " ")
    fmt = lambda u: (f"{u['requests']} запит(ів), {n(u['input_tokens'] + u['output_tokens'])} токенів "
                     f"(вхід {n(u['input_tokens'])} / вихід {n(u['output_tokens'])})")
    limits = ("[ліміти й використання в AI Studio](https://aistudio.google.com/usage)" if provider == "Gemini"
              else "[баланс у консолі xAI](https://console.x.ai)")
    return (f"📊 **Цей хід:** {fmt(turn)} · **Сесія:** {fmt(session)}  \n"
            f"API не повертає залишок лімітів, його видно тут: {limits}")


def open_profile(name: str):
    if not name.strip():
        raise gr.Error("Введіть ім'я")
    uid = storage.user_id(name)
    user = storage.load(uid)
    user["name"] = name.strip()
    storage.save(uid, user)
    return uid, agent.new_conversation(), [], render_user(uid), agent.new_usage()


def respond(user_text, chat, llm_messages, uid, provider, api_key, model, session_usage):
    if not uid:
        raise gr.Error("Спочатку відкрийте профіль")
    api_key = api_key.strip() or os.environ.get(f"{provider.upper()}_API_KEY", "")
    if not api_key:
        raise gr.Error("Введіть API-ключ")
    # free tiers allow only a few requests per minute; the SDK waits and retries on 429
    client = OpenAI(api_key=api_key, base_url=agent.PROVIDERS[provider]["base_url"], max_retries=5)
    turn_usage = agent.new_usage()

    def update():
        session = {k: session_usage[k] + turn_usage[k] for k in turn_usage}
        return "", chat, llm_messages, render_user(uid), render_usage(turn_usage, session, provider), session

    llm_messages.append({"role": "user", "content": user_text})
    chat = chat + [{"role": "user", "content": user_text}]
    yield update()

    try:
        for event in agent.run(client, model, llm_messages, uid, agent.PROVIDERS[provider]["extra"], turn_usage):
            if event[0] == "tool":
                _, name, args, result = event
                chat.append({"role": "assistant",
                             "content": f"args: `{json.dumps(args, ensure_ascii=False)}`\n\nresult: `{json.dumps(result, ensure_ascii=False)[:500]}`",
                             "metadata": {"title": f"🔧 {name}", "status": "done"}})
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


with gr.Blocks(title="Job Hunt Agent") as demo:
    gr.Markdown(DESCRIPTION)
    uid = gr.State("")
    llm_messages = gr.State([])
    session_usage = gr.State(agent.new_usage())

    with gr.Row():
        provider = gr.Dropdown(list(agent.PROVIDERS), value="Gemini", label="Провайдер LLM", scale=1)
        api_key = gr.Textbox(label="API-ключ", type="password", placeholder="порожньо = ключ з .env (GEMINI_API_KEY / GROK_API_KEY)", scale=2)
        model = gr.Textbox(value=agent.PROVIDERS["Gemini"]["model"], label="Модель", scale=1)
    with gr.Row():
        name = gr.Textbox(label="Ваше ім'я", placeholder="Іван Петренко", scale=3)
        open_btn = gr.Button("Відкрити профіль", variant="primary", scale=1)

    with gr.Row():
        with gr.Column(scale=3):
            chatbot = gr.Chatbot(height=560, label="Розмова",
                                 latex_delimiters=[{"left": "$$", "right": "$$", "display": True}])
            msg = gr.Textbox(placeholder="Напишіть повідомлення і натисніть Enter", show_label=False)
            usage_info = gr.Markdown(render_usage(agent.new_usage(), agent.new_usage(), "Gemini"))
        with gr.Column(scale=2):
            profile = gr.Markdown(render_user(""))

    provider.change(lambda p: agent.PROVIDERS[p]["model"], provider, model)
    open_btn.click(open_profile, name, [uid, llm_messages, chatbot, profile, session_usage])
    name.submit(open_profile, name, [uid, llm_messages, chatbot, profile, session_usage])
    msg.submit(respond, [msg, chatbot, llm_messages, uid, provider, api_key, model, session_usage],
               [msg, chatbot, llm_messages, profile, usage_info, session_usage])

if __name__ == "__main__":
    # hosting platforms (Render) pass the port in $PORT and need the app on 0.0.0.0
    demo.launch(server_name=os.environ.get("HOST", "127.0.0.1"), server_port=int(os.environ.get("PORT", 7860)))
