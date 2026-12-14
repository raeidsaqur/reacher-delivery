"""Render matched MuJoCo runs as annotated overhead views. See demo/README.md."""

from pathlib import Path
import subprocess
import gymnasium as gym
from matplotlib import get_data_path
from PIL import Image, ImageDraw, ImageFont
from reacher_delivery.oracle import OrderController, oracle_action


def run(task, policy, **options):
    env = gym.make(f"ReacherDelivery/{task}-v1", **options)
    env.reset(seed=0)
    arm = env.unwrapped
    frames = []
    events = []
    pulse = None
    for t in range(61):
        reward = 0
        if t:
            _, reward, done, truncated, info = env.step(policy(arm))
            assert done == (t == 60) and not truncated and (t == 60 or reward == 0)
            events.extend((t, k) for k in info["events"] if k in "rgby")
            if info["signal"]:
                pulse = t
        frames.append((arm.data.body("body1").xpos[:2].copy(), arm.fingertip, events.copy(), pulse, int(reward)))
    layout = {k: tuple(v) for k, v in arm.ball_positions.items()}
    env.close()
    return layout, frames


ink = "#102D43"
teal = "#00766E"
colors = dict(r="#C73545", g="#00805D", b="#2464C0", y="#FFC847")
fonts = Path(get_data_path()) / "fonts/ttf/DejaVuSans-Bold.ttf"


def panel(title, layout, frames, t):
    img = Image.new("RGB", (1200, 1440), "white")
    draw = ImageDraw.Draw(img)

    def label(x, y, s, size=46, c=ink):
        draw.text((x, y), s, font=ImageFont.truetype(str(fonts), size), fill=c, anchor="mm")

    def point(p):
        return (600 + 2250 * p[0], 655 - 2250 * p[1])

    def disk(p, r, c, edge=None, w=4):
        x, y = p
        draw.ellipse((x - r, y - r, x + r, y + r), fill=c, outline=edge, width=w)

    elbow, tip, events, pulse, reward = frames[t]
    label(600, 72, title, 61)
    center = point((0, 0))
    disk(center, 495, "#F1F6F8", "#CADCE3")
    for r in (225, 450):
        disk(center, r, None, "#DCE8EE")
    path = [point(f[1]) for f in frames[: t + 1]]
    draw.line(path, fill="#529E9C", width=9, joint="curve")
    for p in path[::3]:
        disk(p, 9, teal)
    draw.line([center, point(elbow), point(tip)], fill=ink, width=33, joint="curve")
    for p in (center, point(elbow)):
        disk(p, 30, ink)
        disk(p, 12, "white")
    disk(point(tip), 22, None, "white", 10)
    disk(point(tip), 26, None, ink, 5)
    for k, p in layout.items():
        xy = point(p)
        if k in [v for _, v in events]:
            disk(xy, 57, None, ink, 6)
        disk(xy, 45, colors.get(k, "#B5C5CE"))
        if k in colors:
            label(*xy, k.upper(), 50, ink if k == "y" else "white")
    tape = "  ·  ".join(f"{k.upper()} {step}" for step, k in events)
    label(600, 1230, tape or "No touches", 54)
    status = f"Pulse at {pulse}" if pulse else "No pulse"
    label(
        600, 1340, f"{status}    /    Reward {reward}" if title.startswith("Switch") else f"Reward {reward}", 50, teal
    )
    return img


def render(name, titles, runs, orders, rewards, out):
    assert runs[0][0] == runs[1][0]
    for (_, frames), order, reward in zip(runs, orders, rewards):
        print(name, frames[-1][2:], flush=True)
        assert "".join(v for _, v in frames[-1][2]) == order and frames[-1][-1] == reward
    images = []
    for t in range(61):
        pair = Image.new("RGB", (2400, 1600), "white")
        for i, (title, run_data) in enumerate(zip(titles, runs)):
            pair.paste(panel(title, *run_data, t), (i * 1200, 0))
        if t == 60 or (name == "switch" and t in (10, 15, 25)):
            pair.crop((0, 0, 2400, 1440)).save(out / f"{name}-{t}.png")
        draw = ImageDraw.Draw(pair)
        draw.rectangle((0, 1440, 2400, 1600), fill=ink)
        draw.text((70, 1520), f"Step  {t:02} / 60", font=ImageFont.truetype(str(fonts), 55), fill="white", anchor="lm")
        draw.line((560, 1520, 2310, 1520), fill="#547083", width=17)
        draw.line((560, 1520, 560 + 1750 * t / 60, 1520), fill="#65DDCA", width=17)
        images.append(pair.resize((960, 640), Image.Resampling.LANCZOS))
    images[0].save(
        out / f"{name}.gif", save_all=True, append_images=images[1:], loop=0, duration=[600] + [100] * 59 + [1600]
    )
    with subprocess.Popen(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "960x640",
            "-r",
            "10",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out / f"{name}.mp4"),
        ],
        stdin=subprocess.PIPE,
    ) as proc:
        for frame in [images[0]] * 5 + images + [images[-1]] * 15:
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        assert proc.wait() == 0


if __name__ == "__main__":
    out = Path("renders")
    out.mkdir(exist_ok=True)
    render(
        "sequence4",
        ["Sequence4 · Oracle", "Sequence4 · Reverse"],
        [run("Sequence4", oracle_action), run("Sequence4", OrderController("ybgr"))],
        ["rgby", "ybgr"],
        [1, 0],
        out,
    )
    render(
        "switch",
        ["Switch · No signal", "Switch · Signal"],
        [run("Switch", oracle_action, p_signal=p) for p in (0, 1)],
        ["rbg", "ryg"],
        [1, 1],
        out,
    )
