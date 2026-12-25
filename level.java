import pygame
import math
import sys
import random

pygame.init()

WIDTH, HEIGHT = 800, 600
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Spider-Man Swing Game")

WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED = (200, 30, 30)
BLUE = (50, 50, 200)

clock = pygame.time.Clock()

font = pygame.font.SysFont(None, 36)

class SpiderMan:
    def __init__(self):
        self.length = 250
        self.angle = math.pi / 3   # 60 degrees initial
        self.angular_velocity = 0
        self.angular_acceleration = 0
        self.gravity = 0.4
        self.anchor_x = WIDTH // 4
        self.anchor_y = 120
        self.spider_x = 0
        self.spider_y = 0
        self.swinging = True

    def update(self, push=0):
        if self.swinging:
            # Pendulum physics
            self.angular_acceleration = (-self.gravity / self.length) * math.sin(self.angle)
            self.angular_velocity += self.angular_acceleration
            self.angular_velocity += push  # Add push momentum left/right
            self.angular_velocity *= 0.99   # damping
            self.angle += self.angular_velocity

            # Calculate Spider-Man's position
            self.spider_x = int(self.anchor_x + self.length * math.sin(self.angle))
            self.spider_y = int(self.anchor_y + self.length * math.cos(self.angle))
        else:
            # Free fall if not swinging (simple gravity)
            self.spider_y += 10
            self.spider_x += 5  # Moving forward when falling

    def detach_and_swing(self):
        # Shoot web forward by moving anchor to front and reset angle
        self.anchor_x += 200  # Move anchor forward
        if self.anchor_x > WIDTH - 100:
            self.anchor_x = WIDTH // 4  # Reset anchor position cyclically
        self.angle = math.pi / 4  # Reset swing angle
        self.angular_velocity = 0
        self.swinging = True

    def draw(self, surf):
        # Draw web
        if self.swinging:
            pygame.draw.line(surf, BLACK, (self.anchor_x, self.anchor_y), (self.spider_x, self.spider_y), 3)
        # Draw Spider-Man (simple circle here)
        pygame.draw.circle(surf, RED, (self.spider_x, self.spider_y), 30)

spiderman = SpiderMan()

running = True
while running:
    push = 0
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                running = False
            if event.key == pygame.K_SPACE:
                # Shoot web forward to new anchor point
                spiderman.detach_and_swing()

    keys = pygame.key.get_pressed()
    if keys[pygame.K_RIGHT]:
        push = 0.04  # Push right to add momentum
    elif keys[pygame.K_LEFT]:
        push = -0.04  # Push left to add momentum

    spiderman.update(push)

    screen.fill(WHITE)
    spiderman.draw(screen)

    # Info text
    info = font.render("Press LEFT/RIGHT to swing, SPACE to shoot web, ESC to quit", True, BLUE)
    screen.blit(info, (60, 20))

    pygame.display.flip()
    clock.tick(60)

pygame.quit()
sys.exit()
