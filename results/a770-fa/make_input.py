"""生成可复现的中英文与代码混合输入，不读取本机文档。"""
import hashlib
from pathlib import Path


def make_input():
    # 固定样本序列、UTF-8 编码与换行，保证不同系统输出相同
    lines = []
    for i in range(400):
        a, b, c = (i * 13 + 97) % 157, (i * 7 + 11) % 89, (i * 113 + 17) % 301
        if i % 3 == 0:
            lines.append(f'记录 {i}。早班装入 {a} 个零件，午班补入 {b} 个，次日需要 {c} 个。差额为 {a + b - c}。')
        elif i % 3 == 1:
            lines.append(
                f'On day {i} the reading moved from {a} to {b}. The reference value was {c}. '
                f'The absolute change in the reading was {abs(a - b)} units.'
            )
        else:
            lines.append(f'def batch_{i}(x):\n    return (x * {a} + {b}) % {c + 1}\n')
    return ('\n'.join(lines) + '\n').encode('utf8')


if __name__ == '__main__':
    payload = make_input()
    expected = '1e3f2b540eff8b324aba85ace5b3eea796179d23c9228cf91428d71b2510c824'
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError('生成内容与实测输入不同，请检查文件编码')
    with Path('probe.txt').open('xb') as out:
        out.write(payload)
