"""Normalize scalar encodings and validate observation metadata at the exported public boundary."""
def apply_public_validation(source):
    code = source.read_text()
    key = '    m=block["observed_mask"];v=block["value"]'
    if code.count(key) != 1:
        raise ValueError("Unexpected public validation source")
    normalized = key + '''
    if width == 1:
        if isinstance(m, list):
            if len(m) != 1:
                raise ValueError(f"{name} needs one scalar mask")
            m = m[0]
        if isinstance(v, list):
            if len(v) != 1:
                raise ValueError(f"{name} needs one scalar value")
            v = v[0]
        block["observed_mask"], block["value"] = m, v
    if width == 1 and m == 1 and name in ("mass_kg", "measurement_precision_mm"):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v) or v < 0:
            raise ValueError(f"{name} requires a finite nonnegative value")
    if name in ("measurement_method", "data_quality", "batch_token") and m == 1:
        text_value = isinstance(v, str) and bool(v.strip())
        numeric_value = (not isinstance(v, bool) and isinstance(v, (int, float)) and np.isfinite(v))
        if not (text_value or (name != "measurement_method" and numeric_value)):
            raise ValueError(f"{name} requires a declared category or supported scalar value")
'''
    source.write_text(code.replace(key, normalized))

