import pygame
import matplotlib.pyplot as plt
import multiprocessing
import os
from env import CarEnv
from agent import Agent

def run_simulation(track_id, window_title):
    # Offset the second window so they don't spawn exactly on top of each other
    if track_id == 1:
        os.environ['SDL_VIDEO_WINDOW_POS'] = '100,100'
    else:
        os.environ['SDL_VIDEO_WINDOW_POS'] = '950,100'

    pygame.init()
    WIDTH, HEIGHT = 800, 600
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption(window_title)
    clock = pygame.time.Clock()

    env = CarEnv(track_id=track_id)
    agent = Agent()

    episodes = 100  # should see smart driving well before this
    TRAIN_PER_STEP = 4  # replay training iterations per step
    TARGET_SYNC_EVERY = 5  # sync target network every N episodes

    print("=" * 50)
    print(f"🏎️  DQN Self-Driving Car Training - {window_title}")
    print("=" * 50)

    scores = []
    episodes_list = []
    demo_mode = False

    e = 0
    while e < episodes:
        state = env.reset()
        total_reward = 0
        steps = 0

        while True:
            clock.tick(0)  # uncapped FPS = maximum training speed
            screen.fill((0, 0, 0))

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    agent.save()
                    if scores:
                        plt.figure(figsize=(10, 5))
                        plt.plot(episodes_list, scores, label="Score")
                        plt.xlabel("Episode")
                        plt.ylabel("Total Reward")
                        plt.title(f"Training Progress ({window_title})")
                        plt.legend()
                        plt.savefig(f"training_graph_track{track_id}.png")
                        print(f"📊 Training graph saved as 'training_graph_track{track_id}.png'")
                    pygame.quit()
                    return
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_m:
                        demo_mode = not demo_mode
                        print(f"🔄 Mode switched ({window_title}): {'Demo (AI Only)' if demo_mode else 'Training'}")

            action = agent.act(state, demo=demo_mode)
            next_state, reward, done = env.step(action)

            if not demo_mode:
                agent.remember(state, action, reward, next_state, done)

                # 🔥 multiple training passes per step for faster learning
                for _ in range(TRAIN_PER_STEP):
                    agent.train()

            state = next_state
            total_reward += reward
            steps += 1

            env.render(screen)

            # draw UI info on screen
            font = pygame.font.SysFont("consolas", 18, bold=True)
            mode_text = "DEMO MODE (AI Only)" if demo_mode else "TRAINING MODE"
            mode_color = (0, 255, 0) if demo_mode else (255, 165, 0)
            
            ui_texts = [
                (f"Mode: {mode_text}", mode_color),
                (f"Track: {env.track_id}", (0, 255, 255)),
                (f"Episode: {e}/{episodes}", (255, 255, 255)),
                (f"Score: {total_reward:.1f}", (255, 255, 255)),
                (f"Best: {agent.best_score:.1f}", (255, 255, 0)),
                (f"Epsilon: {agent.epsilon:.3f}", (200, 200, 200)),
                (f"Checkpoints: {env.checkpoints_hit}/{len(env.checkpoints)}", (100, 255, 100)),
                ("Press 'M' to toggle Demo Mode", (150, 150, 150))
            ]
            
            for i, (txt, color) in enumerate(ui_texts):
                surface = font.render(txt, True, color)
                screen.blit(surface, (10, 10 + i * 22))

            pygame.display.update()

            if done:
                if not demo_mode:
                    agent.decay_epsilon()
                    scores.append(total_reward)
                    episodes_list.append(e)

                    # 🏆 save best model automatically
                    is_best = agent.save_best(total_reward)
                    best_marker = " ⭐ NEW BEST!" if is_best else ""

                    print(
                        f"[{window_title}] Ep {e:3d} | "
                        f"Track {env.track_id} | "
                        f"Score: {total_reward:7.1f} | "
                        f"Steps: {steps:4d} | "
                        f"Checkpoints: {env.checkpoints_hit}/{len(env.checkpoints)} | "
                        f"Eps: {agent.epsilon:.3f} | "
                        f"Best: {agent.best_score:.1f}{best_marker}"
                    )

                    # 🔄 sync target network periodically
                    if e % TARGET_SYNC_EVERY == 0 and e > 0:
                        agent.update_target()

                    # 💾 regular checkpoint save
                    if e % 20 == 0 and e > 0:
                        agent.save()
                        
                    e += 1  # only increment episode if training
                else:
                    print(f"🏁 [{window_title}] Demo Run | Track {env.track_id} | Score: {total_reward:7.1f} | Steps: {steps:4d} | Checkpoints: {env.checkpoints_hit}/{len(env.checkpoints)}")
                break

    print(f"\n✅ Training complete for {window_title}!")
    agent.save()
    print(f"[{window_title}] Best score achieved: {agent.best_score:.1f}")

    if scores:
        plt.figure(figsize=(10, 5))
        plt.plot(episodes_list, scores, label="Score")
        plt.xlabel("Episode")
        plt.ylabel("Total Reward")
        plt.title(f"Training Progress ({window_title})")
        plt.legend()
        plt.savefig(f"training_graph_track{track_id}.png")
        print(f"📊 Training graph saved as 'training_graph_track{track_id}.png'")

    pygame.quit()


if __name__ == "__main__":
    multiprocessing.freeze_support()  # Recommended for multiprocessing on Windows
    
    # Create two separate processes for each track
    p1 = multiprocessing.Process(target=run_simulation, args=(1, "Track 1 - AI"))
    p2 = multiprocessing.Process(target=run_simulation, args=(2, "Track 2 - AI"))
    
    print("🚀 Starting Multi-Track AI Simulation...")
    p1.start()
    p2.start()
    
    p1.join()
    p2.join()
    
    print("🏁 All simulations finished successfully!")