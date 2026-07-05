#!/usr/bin/env python3
"""
bot.py - Telegram bot front-end for aadhaar_format.py

Deploy this on Render as a Web Service. It:
  1. Receives a Telegram message containing 2 photos sent together
     as an album (front + back of Aadhaar card).
  2. Runs them through aadhaar_format.py's detection/straightening/
     A4-composition pipeline.
  3. Sends the finished print-ready A4 image back to the user.

Environment variables required (set these in Render's dashboard, not
in code -- never commit your bot token):
  BOT_TOKEN         - from @BotFather on Telegram
  WEBHOOK_BASE_URL  - your Render service's public URL,
                      e.g. https://your-service-name.onrender.com
                      (Render exposes this in the dashboard once deployed)
"""

import os
import asyncio
import logging
import tempfile

from telegram import Update
from telegram.ext import Application, MessageHandler, CommandHandler, ContextTypes, filters

from aadhaar_format import detect_and_straighten, build_a4

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("aadhaar-bot")

BOT_TOKEN = os.environ["BOT_TOKEN"]
WEBHOOK_BASE_URL = os.environ["WEBHOOK_BASE_URL"].rstrip("/")
PORT = int(os.environ.get("PORT", "10000"))  # Render sets PORT automatically

# Buffers incoming album photos per media_group_id while we wait for
# all parts of the album to arrive.
pending_albums: dict[str, list] = {}
album_tasks: dict[str, asyncio.Task] = {}

ALBUM_WAIT_SECONDS = 1.5  # how long to wait for all album parts to land


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Send me the FRONT and BACK photos of your Aadhaar card together, "
        "as one album (select both in your gallery, then send).\n\n"
        "I'll straighten them out, crop the background, and send back a "
        "single print-ready A4 image."
    )


async def process_album(chat_id: int, media_group_id: str, context: ContextTypes.DEFAULT_TYPE):
    """Wait briefly for all photos in the album to arrive, then process."""
    await asyncio.sleep(ALBUM_WAIT_SECONDS)
    photos = pending_albums.pop(media_group_id, [])
    album_tasks.pop(media_group_id, None)

    if len(photos) < 2:
        await context.bot.send_message(
            chat_id,
            "I only received 1 photo. Please send the FRONT and BACK "
            "together as one album (both selected at once)."
        )
        return

    # Use the first two photos received as front and back, in the order sent.
    front_file, back_file = photos[0], photos[1]

    await context.bot.send_message(chat_id, "Got both sides. Processing...")

    with tempfile.TemporaryDirectory() as tmp:
        front_path = os.path.join(tmp, "front.jpg")
        back_path = os.path.join(tmp, "back.jpg")
        output_path = os.path.join(tmp, "aadhaar_a4.png")

        await front_file.download_to_drive(front_path)
        await back_file.download_to_drive(back_path)

        try:
            front_cv = detect_and_straighten(front_path)
            back_cv = detect_and_straighten(back_path)
            build_a4(front_cv, back_cv, output_path)
        except Exception as e:
            log.exception("Processing failed")
            await context.bot.send_message(
                chat_id, f"Something went wrong while processing: {e}"
            )
            return

        await context.bot.send_document(
            chat_id,
            document=open(output_path, "rb"),
            filename="aadhaar_a4.png",
            caption="Here's your A4 print-ready file."
        )


async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    message = update.message
    chat_id = message.chat_id
    photo_file = await message.photo[-1].get_file()  # highest resolution

    media_group_id = message.media_group_id

    if media_group_id is None:
        # Single photo sent alone -- guide the user to send both together.
        await message.reply_text(
            "I received one photo, but I need both FRONT and BACK sent "
            "together as an album. Please select both photos in your "
            "gallery and send them as one message."
        )
        return

    pending_albums.setdefault(media_group_id, []).append(photo_file)

    # Reset/schedule the debounce task so we process once no more parts
    # of this album have arrived for ALBUM_WAIT_SECONDS.
    existing_task = album_tasks.get(media_group_id)
    if existing_task:
        existing_task.cancel()

    album_tasks[media_group_id] = asyncio.create_task(
        process_album(chat_id, media_group_id, context)
    )


def main():
    application = Application.builder().token(BOT_TOKEN).build()

    application.add_handler(CommandHandler("start", start))
    application.add_handler(MessageHandler(filters.PHOTO, handle_photo))

    log.info("Starting webhook on port %s", PORT)
    application.run_webhook(
        listen="0.0.0.0",
        port=PORT,
        url_path=BOT_TOKEN,
        webhook_url=f"{WEBHOOK_BASE_URL}/{BOT_TOKEN}",
    )


if __name__ == "__main__":
    main()
