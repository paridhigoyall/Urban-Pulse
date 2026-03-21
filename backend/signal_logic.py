def calculate_green_time(density):
    if density < 10:
        return 10
    elif density < 20:
        return 20
    else:
        return 40