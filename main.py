#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Навык Яндекс.Алисы → DeepSeek.
Ноль внешних зависимостей (только stdlib), чтобы запускалось где угодно.
Поддерживает "отложенные ответы" (async pattern) для обхода лимита Алисы в 4.5 секунды.
"""
import json
import os
import ssl
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

DEEPSEEK_API_URL = os.getenv("DEEPSEEK_API_URL", "https://api.deepseek.com/v1/chat/completions")
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "").strip()
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
PORT = int(os.getenv("PORT", "8000"))

# Сколько секунд основной поток ждет ответа от DeepSeek.
# Должно быть меньше 4.5 сек (лимит Алисы) с небольшим запасом на сеть.
ANSWER_WAIT_TIMEOUT = 4.0

# Сколько времени хранить "зависший" ответ в кэше (5 минут).
PENDING_TTL = 300

SYSTEM_PROMPT = (
    "Ты — голосовой ассистент в умной колонке Яндекс.Станция. "
    "Отвечай кратко и по делу: 1–3 предложения, без списков и markdown, "
    "текст должен хорошо звучать вслух. Если вопрос требует подробностей — "
    "дай главное и предложи спросить детали."
)

SSL_CTX = ssl.create_default_context()

# --- Хранилище отложенных ответов (thread-safe) ---
_pending_lock = threading.Lock()
_pending_answers = {}  # session_id -> {"status": "pending"|"ready"|"error", "text": str, "ts": float}

EXIT_WORDS = {"пока", "выход", "хватит", "стоп", "завершить"}

CONTINUE_WORDS = {
    # базовые
    "продолжи", "продолжай", "продолжить", "продолжение",
    # "дальше" и вариации
    "дальше", "далее", "что дальше",
    # "повтори ответ"
    "повтори ответ", "повтори", "повтори-ка", "ещё раз", "еще раз",
    # "сообщи ответ"
    "сообщи ответ", "сообщи", "скажи ответ", "озвучь ответ",
    # "ответь"
    "ответь", "ответ", "озвучь",
    # разговорные
    "что там", "ну что там", "где ответ", "какой ответ",
}


def cleanup_pending():
    """Удаляет старые записи, чтобы не текла память."""
    now = time.time()
    with _pending_lock:
        stale = [k for k, v in _pending_answers.items() if now - v["ts"] > PENDING_TTL]
        for k in stale:
            del _pending_answers[k]


def ask_deepseek(text: str) -> str:
    body = {
        "model": DEEPSEEK_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ],
        "max_tokens": 600,
        "temperature": 0.7,
    }
    req = urllib.request.Request(
        DEEPSEEK_API_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60, context=SSL_CTX) as r:
        data = json.loads(r.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"].strip()


def _run_deepseek_in_background(session_id: str, text: str):
    """Фоновая задача: получает ответ от DeepSeek и складывает его в кэш."""
    try:
        answer = ask_deepseek(text)
        if len(answer) > 900:
            answer = answer[:900] + "…"
        with _pending_lock:
            _pending_answers[session_id] = {
                "status": "ready",
                "text": answer,
                "ts": time.time(),
            }
    except Exception as e:
        print(f"Ошибка при запросе к DeepSeek: {e}")
        with _pending_lock:
            _pending_answers[session_id] = {
                "status": "error",
                "text": "DeepSeek не ответил. Попробуй спросить ещё раз.",
                "ts": time.time(),
            }


def alice_response(text: str, end_session: bool = False) -> dict:
    """Формирует корректный ответ для Алисы."""
    return {
        "version": "1.0",
        "response": {
            "end_session": end_session,
            "text": text,
            "tts": text,
        },
    }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, obj, status=200):
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        self._send({"status": "ok", "service": "deepseek-alisa"})

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(length)
            body = json.loads(raw.decode("utf-8"))
        except Exception:
            self._send({"error": "bad_json"}, 400)
            return

        req = body.get("request") or {}
        session = body.get("session") or {}
        session_id = session.get("session_id", "default")

        # ping при сохранении навыка в Яндекс.Диалогах
        if req.get("type") == "ping":
            self._send(alice_response(""))
            return

        text = (req.get("original_utterance") or req.get("command") or "").strip()
        text_lower = text.lower()

        # 1. Запуск навыка (пустой текст при новой сессии)
        if not text:
            if session.get("new"):
                greeting = "Привет! Я твой личный помощник на базе DeepSeek. Готов отвечать на любые вопросы!"
                self._send(alice_response(greeting))
            else:
                self._send(alice_response("Я вас не расслышала. Повторите, пожалуйста."))
            return

        # 2. Команда выхода
        if text_lower in EXIT_WORDS:
            with _pending_lock:
                _pending_answers.pop(session_id, None)
            self._send(alice_response("До встречи! Если что, я всегда здесь.", end_session=True))
            return

        # 3. Команда "продолжи" — отдаем отложенный ответ
        is_continue = (
            text_lower in CONTINUE_WORDS
            or any(phrase in text_lower for phrase in CONTINUE_WORDS if len(phrase) > 4)
        )
        if is_continue:
            with _pending_lock:
                entry = _pending_answers.get(session_id)

            if not entry:
                self._send(alice_response("Нечего продолжать. Задай новый вопрос."))
                return

            if entry["status"] == "pending":
                self._send(alice_response("Ещё думаю. Скажи 'продолжи' через пару секунд."))
                return

            answer = entry["text"]
            with _pending_lock:
                _pending_answers.pop(session_id, None)
            self._send(alice_response(answer))
            return

        # 4. Проверка ключа
        if not DEEPSEEK_API_KEY:
            self._send(alice_response("Не настроен ключ DeepSeek."))
            return

        # 5. Запускаем фоновый запрос и ждем не более ANSWER_WAIT_TIMEOUT секунд
        cleanup_pending()

        with _pending_lock:
            _pending_answers[session_id] = {
                "status": "pending",
                "text": "",
                "ts": time.time(),
            }

        worker = threading.Thread(
            target=_run_deepseek_in_background,
            args=(session_id, text),
            daemon=True,
        )
        worker.start()
        worker.join(timeout=ANSWER_WAIT_TIMEOUT)

        with _pending_lock:
            entry = _pending_answers.get(session_id)

        if entry and entry["status"] == "ready":
            answer = entry["text"]
            with _pending_lock:
                _pending_answers.pop(session_id, None)
            self._send(alice_response(answer))
        elif entry and entry["status"] == "error":
            answer = entry["text"]
            with _pending_lock:
                _pending_answers.pop(session_id, None)
            self._send(alice_response(answer))
        else:
            # DeepSeek не уложился — оставляем "pending" в кэше
            self._send(alice_response(
                "DeepSeek задумался. Скажи 'продолжи', чтобы получить ответ."
            ))


def main():
    server = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    print(f"deepseek-skill слушает :{PORT}")
    server.serve_forever()


if __name__ == "__main__":
    main()
