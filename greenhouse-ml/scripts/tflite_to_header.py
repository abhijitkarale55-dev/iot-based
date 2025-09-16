import argparse
import os
from pathlib import Path


def bytes_to_c_array(data: bytes, var_name: str, wrap: int = 12) -> str:
    lines = [f"const unsigned char {var_name}[] = {{"]
    for i in range(0, len(data), wrap):
        chunk = data[i : i + wrap]
        lines.append("  " + ", ".join(f"0x{b:02x}" for b in chunk) + ",")
    lines.append("};")
    lines.append(f"const unsigned int {var_name}_len = {len(data)};")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Convert TFLite file to C header array")
    parser.add_argument("input_tflite", type=str)
    parser.add_argument("output_header", type=str)
    parser.add_argument("--symbol", type=str, default="g_model")
    parser.add_argument("--namespace", type=str, default="")
    args = parser.parse_args()

    in_path = Path(args.input_tflite)
    out_path = Path(args.output_header)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    data = in_path.read_bytes()
    array_src = bytes_to_c_array(data, args.symbol)

    guard = (args.symbol.upper() + "_H").replace(" ", "_")

    ns_open = f"namespace {args.namespace} {{\n" if args.namespace else ""
    ns_close = "}\n" if args.namespace else ""

    header = (
        f"#pragma once\n"
        f"// Auto-generated from {in_path.name}\n"
        f"#ifndef {guard}\n#define {guard}\n\n"
        f"{ns_open}"
        f"{array_src}\n"
        f"{ns_close}"
        f"#endif // {guard}\n"
    )

    out_path.write_text(header)
    print(f"Wrote header to {out_path}")


if __name__ == "__main__":
    main()

