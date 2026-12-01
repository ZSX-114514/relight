"""relight —— 在一张已经画好的图上，把光重做一遍。

用在哪
    形有了、光不对：生成模型给了一张构图能用的图，但明暗关系不是你要的。
    这个脚本不碰形，只碰光：分色温、补一盏加法光、压暗一侧、阴影偏冷、
    沿亮暗交界勾一道暖边、给亮部返一层辉光、最后收暗角与颗粒。

它不是什么
    它不是 relighting 模型（那不是一回事，IC-Light 之类才是）。它没有 3D 常识，
    不知道光源在哪、物体的法线朝哪。它做的是**按你给的参数做全局与分区调光**，
    所以参数给歪了会立刻难看，而且没法自动修。

每一步都能量
    --report 会在处理前后各打一行：左右半边的平均亮度、R-B 色偏。
    改没改得对，看数字，别只看感觉。
"""
import argparse
import sys

import numpy as np
from PIL import Image, ImageFilter

LUMA = np.array([0.299, 0.587, 0.114], np.float32)


def stats(a, tag):
    h, w = a.shape[:2]
    y = a @ LUMA
    left, right = y[:, : w // 2].mean(), y[:, w // 2:].mean()
    rb_l = (a[:, : w // 2, 0] - a[:, : w // 2, 2]).mean()
    rb_r = (a[:, w // 2:, 0] - a[:, w // 2:, 2]).mean()
    print("%-8s 左 %.4f  右 %.4f  左R-B %+.4f  右R-B %+.4f" % (tag, left, right, rb_l, rb_r))
    return left, right


def relight(a, args):
    h, w = a.shape[:2]
    XX, YY = np.meshgrid(np.arange(w), np.arange(h))
    luma0 = a @ LUMA

    # 1) 色温分离：左偏暖、右偏冷，过渡位置可调
    ramp = np.clip((XX / w - args.warm_at) / args.warm_span, 0, 1)[..., None]
    warm = np.array([args.warm_r, 1.0, args.warm_b], np.float32)
    cool = np.array([args.cool_r, args.cool_g, args.cool_b], np.float32)
    out = a * (warm * (1 - ramp) + cool * ramp)

    # 2) 补一盏加法光：已经亮的地方不再叠，否则糊成白块
    LX, LY = args.lamp_x * w, args.lamp_y * h
    d = np.sqrt(((XX - LX) / (0.55 * w)) ** 2 + ((YY - LY) / (0.55 * h)) ** 2)
    headroom = np.clip(1.0 - luma0 / 0.80, 0, 1)
    glow = (np.clip(1.0 - d, 0, 1) ** 2.4) * headroom * args.lamp
    out += np.stack([glow, glow * 0.72, glow * 0.40], -1)

    # 3) 压暗一侧
    if args.darken > 0:
        side = np.clip((XX / w - args.darken_from) / max(1e-6, 1.0 - args.darken_from), 0, 1)
        out *= (1.0 - args.darken * side ** 1.3)[..., None]

    # 4) 阴影偏冷（只给压暗的那一侧，否则会把压暗顶回来）
    if args.shadow_cool > 0:
        luma1 = out @ LUMA
        side = np.clip((XX / w - args.darken_from) / max(1e-6, 1.0 - args.darken_from), 0, 1)
        shadow = (np.clip((0.30 - luma1) / 0.30, 0, 1) ** 1.2) * side
        out += np.stack([shadow * 0.010, shadow * 0.016, shadow * 0.040], -1) * args.shadow_cool

    # 5) 沿亮暗交界勾一道暖边
    if args.rim > 0:
        luma1 = out @ LUMA
        blurred = np.asarray(
            Image.fromarray((np.clip(luma1, 0, 1) * 255).astype(np.uint8))
            .filter(ImageFilter.GaussianBlur(6)), np.float32) / 255.0
        edge = np.clip(luma1 - blurred, 0, 0.35) / 0.35
        side = np.clip((args.rim_until * w - XX) / (0.25 * w), 0, 1)
        rim = edge * side * np.clip(1.0 - d, 0, 1) * args.rim
        out += np.stack([rim, rim * 0.70, rim * 0.38], -1)

    # 6) 亮部返一层辉光
    if args.bloom > 0:
        luma1 = out @ LUMA
        hi = np.clip((luma1 - 0.70) / 0.30, 0, 1)
        hi = np.asarray(Image.fromarray((hi * 255).astype(np.uint8))
                        .filter(ImageFilter.GaussianBlur(args.bloom_radius)), np.float32) / 255.0
        out += hi[..., None] * np.array([0.20, 0.13, 0.07], np.float32) * args.bloom

    # 7) 暗角 + 颗粒
    r2 = ((XX - w / 2) / (w * 0.60)) ** 2 + ((YY - h / 2) / (h * 0.60)) ** 2
    out *= np.clip(1.0 - r2 * args.vignette, 0, 1)[..., None]
    if args.grain > 0:
        rng = np.random.default_rng(args.seed)
        out += rng.normal(0, args.grain, (h, w, 3)).astype(np.float32)
    return np.clip(out, 0, 1)


def main():
    p = argparse.ArgumentParser(description="在一张已经画好的图上把光重做一遍")
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--report", action="store_true", help="处理前后各打一行亮度/色偏")

    g = p.add_argument_group("色温分离")
    g.add_argument("--warm-at", type=float, default=0.30, help="暖区结束、开始过渡的位置(0-1)")
    g.add_argument("--warm-span", type=float, default=0.45, help="过渡宽度(0-1)")
    g.add_argument("--warm-r", type=float, default=1.075)
    g.add_argument("--warm-b", type=float, default=0.905)
    g.add_argument("--cool-r", type=float, default=0.905)
    g.add_argument("--cool-g", type=float, default=0.975)
    g.add_argument("--cool-b", type=float, default=1.105)

    g2 = p.add_argument_group("灯光")
    g2.add_argument("--lamp", type=float, default=0.22, help="补光强度，0 关掉")
    g2.add_argument("--lamp-x", type=float, default=0.075, help="光源位置 x (0-1)")
    g2.add_argument("--lamp-y", type=float, default=0.335, help="光源位置 y (0-1)")

    g3 = p.add_argument_group("压暗与阴影")
    g3.add_argument("--darken", type=float, default=0.42, help="右侧压暗量，0 关掉")
    g3.add_argument("--darken-from", type=float, default=0.46)
    g3.add_argument("--shadow-cool", type=float, default=1.0, help="阴影偏冷强度，0 关掉")

    g4 = p.add_argument_group("边缘与收尾")
    g4.add_argument("--rim", type=float, default=0.42, help="暖边强度，0 关掉")
    g4.add_argument("--rim-until", type=float, default=0.62)
    g4.add_argument("--bloom", type=float, default=1.0)
    g4.add_argument("--bloom-radius", type=float, default=28.0)
    g4.add_argument("--vignette", type=float, default=0.32)
    g4.add_argument("--grain", type=float, default=0.005)
    g4.add_argument("--seed", type=int, default=0)

    args = p.parse_args()

    img = Image.open(args.input).convert("RGB")
    a = np.asarray(img, np.float32) / 255.0
    if args.report:
        print("尺寸 %dx%d" % img.size)
        stats(a, "原图")
    out = relight(a, args)
    if args.report:
        left0, right0 = stats(a, "原图")
        left1, right1 = stats(out, "处理后")
        print("左右亮度比 %.2f → %.2f" % (left0 / max(right0, 1e-6), left1 / max(right1, 1e-6)))
    Image.fromarray((out * 255).astype(np.uint8)).save(args.output)
    print("写到 " + args.output)


if __name__ == "__main__":
    sys.exit(main())
