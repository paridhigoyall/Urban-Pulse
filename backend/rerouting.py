
def suggest_route(density):
    if density > 20:
        return "🔴 Take Alternate Route"
    elif density > 10:
        return "🟡 Moderate Traffic"
    else:
        return "🟢 Route Clear"