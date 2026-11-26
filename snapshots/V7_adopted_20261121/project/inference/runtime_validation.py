"""Normalize scalar encodings and validate observation metadata at the exported public boundary."""
def apply_public_validation(source):
    code = source.read_text()
    key = '    m=block["observed_mask"];v=block["value"]'
    if code.count(key) != 1:
        raise ValueError("Unexpected public validation source")
    normalized = key + '''
    if width in (None, 1):
        if isinstance(m, list):
            if len(m) != 1:
                raise ValueError(f"{name} needs one scalar mask")
            m = m[0]
        if isinstance(v, list):
            if len(v) != 1:
                raise ValueError(f"{name} needs one scalar value")
            v = v[0]
        block["observed_mask"], block["value"] = m, v
    if width is not None and isinstance(m, list) and isinstance(v, list):
        for flag, item in zip(m, v):
            if flag == 1 and not finite_public_number(item):
                raise ValueError(f"{name} requires a finite number for every observed component")
    if name == "repeat_index" and m == 1:
        if not finite_public_number(v) or v < 0 or not float(v).is_integer():
            raise ValueError("repeat_index requires a nonnegative integer")
    if width == 1 and m == 1 and name in ("mass_kg", "measurement_precision_mm"):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not finite_public_number(v) or v < 0:
            raise ValueError(f"{name} requires a finite nonnegative value")
    if name in ("measurement_method", "data_quality", "batch_token") and m == 1:
        text_value = isinstance(v, str) and bool(v.strip())
        numeric_value = (not isinstance(v, bool) and isinstance(v, (int, float)) and finite_public_number(v))
        if not (text_value or (name != "measurement_method" and numeric_value)):
            raise ValueError(f"{name} requires a declared category or supported scalar value")
'''
    vector_start = "def vector(value, n, name):"
    checked_vector = """def finite_public_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        return False
    try:
        return bool(np.isfinite(float(value)))
    except (OverflowError, ValueError):
        return False


def vector(value, n, name):
    if not isinstance(value, (list, tuple, np.ndarray)) or len(value) != n or not all(finite_public_number(x) for x in value):
        raise ValueError(f"{name} requires {n} finite numeric components")
"""
    if code.count(vector_start) != 1:
        raise ValueError("Unexpected numeric-vector validation source")
    source.write_text(code.replace(key, normalized).replace(vector_start, checked_vector))

