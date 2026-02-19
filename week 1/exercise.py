'''Exercise 1'''

try:
    number: int = int(input("Enter a positive integer: "))
    if number<= 0:
        print("not a positive number")
except ValueError:
    print("You must enter a whole number.")

total = 0
for i in range(1, number+1):
    total = total + i

print(f"Sum of numbers from 1 to {number} is: {total}")

'''Exercise 2'''
class Rectangle:
    def __init__(self, length: int, width: int):
        self.length = length
        self.width = width

    def area(self):
        return self.length * self.width 

def print_area(rect: Rectangle):
    print(f"Area of rectangle: {rect.area()}")

r = Rectangle(5, 3)
print_area(r)

'''Exercise 3'''
import numpy as np 

a = np.random.randint(1,101, size=(10,10))
b = a.copy()
b[b>50] = -1

print(f"Original {a}")
print(f"Modified: {b}")

'''
Exercise FOUR
'''

import matplotlib.pyplot as plt

x = np.linspace(0, 2 * np.pi, 100)
y_sin = np.sin(x)
y_cos = np.cos(x)

plt.plot(x, y_sin, label="sin(x)")
plt.plot(x, y_cos, label="cos(x)")
plt.xlabel("x (radians)")
plt.ylabel("value")
plt.title("Sine and Cosine from 0 to 2pi")
plt.legend()
plt.grid(True)
plt.show()

'''EXercise 5'''

import cv2 
from sklearn.feature_extraction.image import _extract_patches

img_path = "/user/HS401/dd00697/Documents/aml-labs/week 1/dog.jpg"
img = cv2.imread(img_path)

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

h, w = gray.shape 
h4 = (h // 4) * 4 
w4 = (h // 4) * 4 

gray = gray[:h4, :h4]

patches = _extract_patches(gray, patch_shape=(4,4),  extraction_step=(4,4))

avg_grid = patches.mean(axis=(2,3))
avg_img = avg_grid.astype(np.uint8)

plt.figure()
plt.title("4x4 block average intensity")
plt.imshow(avg_img, cmap="gray", vmin=0, vmax=255)
plt.show()