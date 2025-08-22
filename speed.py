import math

def calculate_speed(p1, p2, ppm, fps):
    dist_pixels = math.dist(p1, p2)
    dist_meters = dist_pixels / ppm
    speed_mps = dist_meters * fps
    speed_kph = speed_mps * 3.6
    return speed_kph
