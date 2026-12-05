"""Shared helpers for the GGUF tools: import the `gguf` package and copy metadata between files."""
import os
import sys

try:
    import gguf  # pip install gguf
except ImportError:  # fall back to the copy that ships with llama.cpp
    root = os.environ.get("LLAMA_CPP_DIR")
    if not root:
        sys.exit("gguf package not found: `pip install gguf` or set LLAMA_CPP_DIR to a llama.cpp checkout")
    sys.path.insert(0, os.path.join(root, "gguf-py"))
    import gguf  # noqa: E402


def architecture(reader: "gguf.GGUFReader") -> str:
    return reader.fields[gguf.Keys.General.ARCHITECTURE].contents()


def copy_metadata(reader: "gguf.GGUFReader", writer: "gguf.GGUFWriter") -> None:
    """Copy every key/value pair except the ones the writer manages itself (architecture, GGUF.*, split.*)."""
    for field in reader.fields.values():
        if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith(("GGUF.", "split.")):
            continue
        value_type = field.types[0]
        sub_type = field.types[-1] if value_type == gguf.GGUFValueType.ARRAY else None
        writer.add_key_value(field.name, field.contents(), value_type, sub_type=sub_type)


def write_raw(writer: "gguf.GGUFWriter", tensors, endianess) -> None:
    """Write tensors exactly as stored in their source file (no re-quantization)."""
    for t in tensors:
        writer.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for t in tensors:
        writer.write_tensor_data(t.data, tensor_endianess=endianess)
    writer.close()
