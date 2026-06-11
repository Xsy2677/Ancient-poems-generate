from gui.app import PoemGUI
import tkinter as tk


if __name__ == "__main__":
    root = tk.Tk()
    app = PoemGUI(root)
    root.mainloop()