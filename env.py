import pygame
import numpy as np
import math
import random
from utils.helper import get_sensors, draw_sensors

WIDTH, HEIGHT = 800, 600
MAX_STEPS = 1000  # longer episodes for better learning

# 🏁 Track configurations
TRACKS = [
    {
        "id": 1,
        "image": "assets/track1.png",
        "start_pos": (100, 300),
        "start_angle": -90,
        "checkpoints": [
            (150, 300), (250, 150), (400, 100), (550, 150),
            (650, 300), (550, 450), (400, 500), (250, 450)
        ]
    },
    {
        "id": 2,
        "image": "assets/track2.png",
        "start_pos": (400, 540),  # Placed perfectly before CP1
        "start_angle": 0,         # Facing RIGHT to flow correctly
        "checkpoints": [
            (600, 500), (700, 250), (500, 100), 
            (250, 100), (100, 300), (250, 550)
        ]
    }
]

CHECKPOINT_RADIUS = 50  # how close the car needs to be to "hit" a checkpoint

class CarEnv:
    def __init__(self, track_id=None):
        self.track_id_preference = track_id

        # 🎯 define ROAD color manually (from your track)
        self.ROAD_COLOR = (160, 160, 160)  # gray road (adjust if needed)
        
        self.car_img = pygame.image.load("assets/car.png")
        self.car_img = pygame.transform.scale(self.car_img, (40, 20))  # adjusted scaling
        self.orig_car_img = self.car_img  # original for smooth rotation

        # Preload track images
        for t in TRACKS:
            try:
                img = pygame.image.load(t["image"])
                t["surface"] = pygame.transform.scale(img, (WIDTH, HEIGHT))
            except:
                print(f"⚠️ Could not load {t['image']}")

        self.reset()

    def reset(self):
        # 🎲 Pick specific track or randomly pick a track
        valid_tracks = [t for t in TRACKS if "surface" in t]
        if not valid_tracks:
            raise Exception("No track images loaded. Check your assets folder.")
            
        if self.track_id_preference is not None:
            self.current_track = next((t for t in valid_tracks if t["id"] == self.track_id_preference), valid_tracks[0])
        else:
            self.current_track = random.choice(valid_tracks)
            
        self.track = self.current_track["surface"]
        self.track_id = self.current_track["id"]
        self.checkpoints = self.current_track["checkpoints"]

        # ✅ Set starting position based on track
        self.x, self.y = self.current_track["start_pos"]
        self.angle = self.current_track["start_angle"]
        
        # 🚀 AUTO-RECOVERY: Scan for the nearest valid road pixel if spawned on grass!
        def is_safe_spawn(tx, ty):
            # Check a 30x30 bounding box around the point to ensure it's deeply on the road, not an edge.
            for dx in [-15, 0, 15]:
                for dy in [-15, 0, 15]:
                    if not self.is_on_road(tx + dx, ty + dy):
                        return False
            return True

        if not is_safe_spawn(self.x, self.y):
            found_road = False
            for radius in range(10, 500, 20):
                for angle in range(0, 360, 15):
                    test_x = self.x + radius * math.cos(math.radians(angle))
                    test_y = self.y + radius * math.sin(math.radians(angle))
                    if 0 <= test_x < WIDTH and 0 <= test_y < HEIGHT:
                        if is_safe_spawn(test_x, test_y):
                            self.x, self.y = test_x, test_y
                            found_road = True
                            print(f"🔧 Auto-corrected Start Pos for Track {self.track_id} to safe center: ({self.x:.0f}, {self.y:.0f})")
                            break
                if found_road:
                    break

        # 🐛 DEBUG SUPPORT: Print pixel color at start to verify placement
        try:
            start_color = self.track.get_at((int(self.x), int(self.y)))
            print(f"🚦 Track {self.track_id} | Start Pos: ({self.x:.0f}, {self.y:.0f}) | Angle: {self.angle} | Color: {start_color}")
        except Exception as e:
            pass

        self.speed = 3.0  # base speed
        self.done = False
        self.time_alive = 0

        # 🏁 checkpoint tracking
        self.next_checkpoint = 0
        self.checkpoints_hit = 0
        self.steps_since_checkpoint = 0  # To prevent loitering
        self.recent_positions = []       # 🚫 Stagnation tracking

        # 📏 distance tracking for forward movement reward
        self.prev_x = self.x
        self.prev_y = self.y
        self.prev_cp_dist = self.get_dist_to_next_cp()

        return self.get_state()

    def get_dist_to_next_cp(self):
        if len(self.checkpoints) == 0:
            return 0
        cp_idx = self.next_checkpoint % len(self.checkpoints)
        cp = self.checkpoints[cp_idx]
        return math.sqrt((self.x - cp[0])**2 + (self.y - cp[1])**2)

    # 🧠 STATE = 5 sensors + normalized angle + normalized speed = 7 inputs
    def get_state(self):
        sensors = get_sensors(self.x, self.y, self.angle, self.track)
        return np.array(sensors + [(self.angle % 360) / 360.0, self.speed / 5.0])

    # 🎯 collision logic
    def is_on_road(self, x, y):
        try:
            color = self.track.get_at((int(x), int(y)))
            r, g, b, _ = color

            # ✅ Flexible ROAD detection (allows shading/scaling artifacts)
            if abs(r - g) < 30 and abs(g - b) < 30 and abs(r - b) < 30 and (50 <= r <= 230):
                return True

            return False
        except:
            return False

    # 🏁 check if car reached next sequentially required checkpoint
    def check_checkpoint(self):
        if len(self.checkpoints) == 0:
            return False
            
        cp_idx = self.next_checkpoint % len(self.checkpoints)
        cp = self.checkpoints[cp_idx]
        dist = math.sqrt((self.x - cp[0])**2 + (self.y - cp[1])**2)
        
        if dist < CHECKPOINT_RADIUS:
            self.next_checkpoint += 1
            self.checkpoints_hit += 1
            return True
        return False

    def step(self, action):
        # actions: 0 = left, 1 = right, 2 = forward (accelerate), 3 = brake/slow
        if action == 0:
            self.angle -= 5
        elif action == 1:
            self.angle += 5
        elif action == 2:
            self.speed = min(self.speed + 0.1, 5.0)  # accelerate up to max
        elif action == 3:
            self.speed = max(self.speed - 0.2, 1.5)   # brake down to min

        # save previous position for distance reward
        self.prev_x = self.x
        self.prev_y = self.y

        # move forward
        self.x += self.speed * math.cos(math.radians(self.angle))
        self.y += self.speed * math.sin(math.radians(self.angle))

        self.time_alive += 1
        self.recent_positions.append((self.x, self.y))
        if len(self.recent_positions) > 30:
            self.recent_positions.pop(0)

        # 📏 distance traveled this step
        dist_moved = math.sqrt((self.x - self.prev_x)**2 + (self.y - self.prev_y)**2)

        # 🎯 REDESIGNED REWARD SYSTEM
        reward = 0.0

        if not self.is_on_road(self.x, self.y):
            # 🚧 CRASHED — heavy penalty
            reward = -200.0
            self.done = True

        elif self.time_alive >= MAX_STEPS:
            # ⏰ survived the whole episode — big bonus!
            reward = 100.0
            self.done = True

        else:
            # ✅ alive on road — small base reward
            reward = 1.0
            self.steps_since_checkpoint += 1

            # 🏁 PROGRESS-BASED REWARD & WRONG DIRECTION PENALTY
            current_cp_dist = self.get_dist_to_next_cp()
            dist_delta = self.prev_cp_dist - current_cp_dist
            
            # Reward moving closer, heavily penalize moving away
            reward += dist_delta * 2.0  
            self.prev_cp_dist = current_cp_dist

            # 🏁 SEQUENTIAL CHECKPOINT SYSTEM
            if self.check_checkpoint():
                reward += 50.0  # Large reward for correct sequential checkpoint
                self.steps_since_checkpoint = 0  # reset loitering timer
                self.recent_positions.clear()
                self.prev_cp_dist = self.get_dist_to_next_cp()

            # 🚫 STAGNATION PENALTY (ANTI-CHEAT)
            if len(self.recent_positions) == 30:
                old_x, old_y = self.recent_positions[0]
                dist_moved_30 = math.sqrt((self.x - old_x)**2 + (self.y - old_y)**2)
                if dist_moved_30 < 20:  # Barely moved in 30 steps!
                    reward -= 5.0
                    
            if self.steps_since_checkpoint > 100:
                reward -= 5.0  # Heavy penalty for loitering

            # ⚠️ proximity warning — penalize getting close to walls
            sensors = get_sensors(self.x, self.y, self.angle, self.track)
            front_sensor = sensors[2]  # front sensor (index 2 in 5-sensor array)
            if front_sensor < 0.2:
                reward -= 5.0  # wall ahead, should turn
            elif front_sensor < 0.4:
                reward -= 2.0  # getting close

            # 🔄 small penalty for excessive turning (encourages smoother driving)
            if action == 0 or action == 1:
                reward -= 0.5

        return self.get_state(), reward, self.done

    def render(self, screen):
        screen.blit(self.track, (0, 0))

        # draw checkpoints (green = hit, yellow = next, gray = future)
        if len(self.checkpoints) > 0:
            current_target = self.next_checkpoint % len(self.checkpoints)
            for i, cp in enumerate(self.checkpoints):
                if i == current_target:
                    color = (255, 255, 0)  # Next target (Yellow)
                elif i < self.next_checkpoint and self.next_checkpoint > 0:
                    color = (0, 200, 0)    # Already hit (Green)
                else:
                    color = (100, 100, 100)  # Future (Gray)
                pygame.draw.circle(screen, color, cp, 8)
                
                # Draw index text on checkpoint
                font = pygame.font.SysFont("consolas", 12, bold=True)
                text = font.render(str(i + 1), True, (255, 255, 255))
                screen.blit(text, (cp[0] - 5, cp[1] - 5))

        # 🟢 Optional Visual Debug: Draw starting position
        start_x, start_y = self.current_track["start_pos"]
        pygame.draw.circle(screen, (0, 0, 255), (int(start_x), int(start_y)), 6)  # Blue circle at start pos
        
        # 🧭 Optional Visual Debug: Draw line from car to next checkpoint
        if len(self.checkpoints) > 0:
            cp_idx = self.next_checkpoint % len(self.checkpoints)
            cp = self.checkpoints[cp_idx]
            pygame.draw.line(screen, (0, 255, 255), (int(self.x), int(self.y)), cp, 2)

        # draw car (smooth rotation using orig_car_img)
        rotated_car = pygame.transform.rotate(self.orig_car_img, -self.angle)
        rect = rotated_car.get_rect(center=(int(self.x), int(self.y)))
        screen.blit(rotated_car, rect.topleft)

        # draw sensors
        draw_sensors(screen, self.x, self.y, self.angle, self.track)

        # UI display moved to main.py for cleaner handling, 
        # but if we keep it here, we'll let main override or just draw nothing here.
        # Removing HUD from here to handle it fully in main.py for Mode/Score/Ep integration.