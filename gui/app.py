import tkinter as tk
from tkinter import messagebox

from generate.generator import PoemGenerator


class PoemGUI:

    def __init__(self, root):

        self.root = root
        self.root.title("七言绝句生成系统")
        self.root.geometry("600x520")

        self.generator = None

        tk.Label(
            root,
            text="七言绝句生成系统",
            font=("Microsoft YaHei", 18)
        ).pack(pady=10)

        tk.Label(root, text="选择模型").pack()

        self.model_var = tk.StringVar(value="gru")

        tk.Radiobutton(
            root,
            text="GRU",
            variable=self.model_var,
            value="gru"
        ).pack()

        tk.Radiobutton(
            root,
            text="Transformer",
            variable=self.model_var,
            value="transformer"
        ).pack()

        tk.Label(root, text="生成模式").pack(pady=5)

        self.mode_var = tk.StringVar(value="first")

        tk.Radiobutton(
            root,
            text="首句续写",
            variable=self.mode_var,
            value="first"
        ).pack()

        tk.Radiobutton(
            root,
            text="藏头诗",
            variable=self.mode_var,
            value="acrostic"
        ).pack()

        tk.Label(root, text="输入内容").pack(pady=5)

        self.input_entry = tk.Entry(
            root,
            width=40,
            font=("Microsoft YaHei", 12)
        )
        self.input_entry.pack()

        self.input_entry.insert(
            0,
            "春风又绿江南岸"
        )

        tk.Label(root, text="Top-k").pack(pady=5)

        self.k_entry = tk.Entry(root, width=10)
        self.k_entry.pack()
        self.k_entry.insert(0, "12")

        tk.Label(root, text="Temperature").pack(pady=5)

        self.temp_entry = tk.Entry(root, width=10)
        self.temp_entry.pack()
        self.temp_entry.insert(0, "0.7")

        tk.Button(
            root,
            text="生成诗歌",
            command=self.generate_poem,
            width=20
        ).pack(pady=15)

        self.result_text = tk.Text(
            root,
            height=8,
            width=60,
            font=("Microsoft YaHei", 12)
        )
        self.result_text.pack(pady=10)

    def load_generator(self):

        model_type = self.model_var.get()

        self.generator = PoemGenerator(
            model_type=model_type
        )

    def generate_poem(self):

        try:
            model_type = self.model_var.get()
            mode = self.mode_var.get()
            user_input = self.input_entry.get().strip()

            k = int(self.k_entry.get())
            temperature = float(self.temp_entry.get())

            self.generator = PoemGenerator(
                model_type=model_type
            )

            if mode == "first":

                if len(user_input) != 7:
                    messagebox.showerror(
                        "输入错误",
                        "首句续写模式请输入7个汉字"
                    )
                    return

                poem = self.generator.continue_first_line(
                    user_input,
                    k=k,
                    temperature=temperature
                )

            else:

                if len(user_input) != 4:
                    messagebox.showerror(
                        "输入错误",
                        "藏头诗模式请输入4个汉字"
                    )
                    return

                poem = self.generator.generate_acrostic(
                    user_input,
                    k=k,
                    temperature=temperature
                )

            poem = poem.replace("。", "。\n")

            self.result_text.delete("1.0", tk.END)
            self.result_text.insert(tk.END, poem)

        except Exception as e:

            messagebox.showerror(
                "运行错误",
                str(e)
            )


if __name__ == "__main__":

    root = tk.Tk()

    app = PoemGUI(root)

    root.mainloop()
