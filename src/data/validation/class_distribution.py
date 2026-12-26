import re


def propose(dataset, label):
    text = re.sub("[^a-z]+", " ", label.lower()).strip()
    if not text:
        return "", "", "ambiguous", "Missing source label"
    crop = text.split(" ")[0]
    crop = {"bell": "pepper", "soyabean": "soybean"}.get(crop, crop)
    if "healthy" in text:
        return crop, "Healthy", "include", "Explicit healthy label. Background unknown"
    if dataset == "plantdoc" and re.fullmatch(r"\w+( pepper)? leaf", text):
        return crop, "Healthy", "ambiguous", "Crop only. Verify health and background"
    if "target spot" in text:
        return (
            crop,
            "Spot",
            "ambiguous",
            "Target spot is distinct from bacterial and Septoria spot",
        )
    for term, category in [
        ("rust", "Rust"),
        ("powdery mildew", "Mildew"),
        ("downy mildew", "Mildew"),
        ("early blight", "Blight"),
        ("late blight", "Blight"),
        ("bacterial spot", "Spot"),
        ("septoria", "Spot"),
    ]:
        if (" " + term + " ") in (" " + text + " "):
            return (
                crop,
                category,
                "include",
                "Explicit disease family. Preserve host and subtype",
            )
    for term, category in [("blight", "Blight"), ("spot", "Spot")]:
        if (" " + term + " ") in (" " + text + " "):
            return (
                crop,
                category,
                "ambiguous",
                "Unspecified or different subtype. Review scope",
            )
    return crop, "", "exclude", "No explicit match to manuscript categories"
