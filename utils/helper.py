import math
import pygame

# 🔄 Rotate image (car rotation)
def rotate_image(image, angle):
    return pygame.transform.rotate(image, angle)


# 📏 Distance between two points
def distance(p1, p2):
    return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)


# 🚧 Check collision with track (white = wall)
def check_collision(x, y, track_surface):
    try:
        color = track_surface.get_at((int(x), int(y)))
        r, g, b, _ = color

        # ✅ Flexible ROAD detection (allows shading/scaling artifacts)
        # Gray means r, g, b are similar, and not too dark/bright
        if abs(r - g) < 30 and abs(g - b) < 30 and abs(r - b) < 30 and (50 <= r <= 230):
            return False  # safe

        return True  # crash (grass or border)

    except:
        return True


# 📡 Sensor ray (VERY IMPORTANT for AI)
def cast_ray(x, y, angle, track_surface, max_distance=150):
    length = 0
    
    while length < max_distance:
        test_x = int(x + length * math.cos(math.radians(angle)))
        test_y = int(y + length * math.sin(math.radians(angle)))

        try:
            color = track_surface.get_at((test_x, test_y))
            r, g, b, _ = color

            # stop when NOT on gray road (flexible check)
            if not (abs(r - g) < 30 and abs(g - b) < 30 and abs(r - b) < 30 and 50 <= r <= 230):
                break

        except:
            break

        length += 1

    return length


# 📡 Get multiple sensor readings — 5 directions for better awareness
def get_sensors(x, y, angle, track_surface):
    angles = [-90, -45, 0, 45, 90]  # hard left, left, front, right, hard right
    distances = []

    for a in angles:
        dist = cast_ray(x, y, angle + a, track_surface)
        distances.append(dist / 150)  # normalize

    return distances


# 🎯 Draw sensors (for visualization)
def draw_sensors(screen, x, y, angle, track_surface):
    angles = [-90, -45, 0, 45, 90]
    colors = [(255, 255, 0), (255, 165, 0), (255, 0, 0), (255, 165, 0), (255, 255, 0)]

    for i, a in enumerate(angles):
        length = cast_ray(x, y, angle + a, track_surface)
        end_x = int(x + length * math.cos(math.radians(angle + a)))
        end_y = int(y + length * math.sin(math.radians(angle + a)))

        pygame.draw.line(screen, colors[i], (x, y), (end_x, end_y), 2)