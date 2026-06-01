import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

import matplotlib.pyplot as plt


class RestaurantRatingPredictor:

    def __init__(self, root):

        self.root = root
        self.root.title("Restaurant Rating Prediction System")
        self.root.geometry("1000x700")

        self.df = None
        self.model = None

        self.create_gui()

    def create_gui(self):

        title = tk.Label(
            self.root,
            text="Restaurant Rating Prediction System",
            font=("Segoe UI", 20, "bold")
        )
        title.pack(pady=10)

        button_frame = tk.Frame(self.root)
        button_frame.pack(pady=10)

        ttk.Button(
            button_frame,
            text="Load Dataset",
            command=self.load_dataset
        ).grid(row=0, column=0, padx=10)

        ttk.Button(
            button_frame,
            text="Train Model",
            command=self.train_model
        ).grid(row=0, column=1, padx=10)

        ttk.Button(
            button_frame,
            text="Feature Importance",
            command=self.show_importance
        ).grid(row=0, column=2, padx=10)

        self.dataset_info = tk.Label(
            self.root,
            text="No Dataset Loaded",
            font=("Segoe UI", 11)
        )

        self.dataset_info.pack()

        self.output_box = tk.Text(
            self.root,
            width=100,
            height=18,
            font=("Consolas", 10)
        )

        self.output_box.pack(pady=10)

        prediction_frame = tk.LabelFrame(
            self.root,
            text="Predict Restaurant Rating"
        )

        prediction_frame.pack(
            fill="x",
            padx=20,
            pady=10
        )

        tk.Label(
            prediction_frame,
            text="Votes"
        ).grid(row=0, column=0, padx=10, pady=10)

        self.votes_entry = tk.Entry(
            prediction_frame,
            width=15
        )

        self.votes_entry.grid(row=0, column=1)

        tk.Label(
            prediction_frame,
            text="Average Cost for Two"
        ).grid(row=0, column=2)

        self.cost_entry = tk.Entry(
            prediction_frame,
            width=15
        )

        self.cost_entry.grid(row=0, column=3)

        tk.Label(
            prediction_frame,
            text="Price Range"
        ).grid(row=0, column=4)

        self.price_entry = tk.Entry(
            prediction_frame,
            width=15
        )

        self.price_entry.grid(row=0, column=5)

        ttk.Button(
            prediction_frame,
            text="Predict Rating",
            command=self.predict_rating
        ).grid(row=0, column=6, padx=20)

        self.prediction_label = tk.Label(
            prediction_frame,
            text="Predicted Rating: --",
            font=("Segoe UI", 13, "bold")
        )

        self.prediction_label.grid(
            row=1,
            column=0,
            columnspan=7,
            pady=15
        )

    def load_dataset(self):

        file_path = filedialog.askopenfilename(
            filetypes=[("CSV Files", "*.csv")]
        )

        if not file_path:
            return

        try:

            self.df = pd.read_csv(file_path)

            rows, cols = self.df.shape

            self.dataset_info.config(
                text=f"Dataset Loaded Successfully | Rows: {rows} | Columns: {cols}"
            )

            self.output_box.delete(
                1.0,
                tk.END
            )

            self.output_box.insert(
                tk.END,
                "Dataset Loaded Successfully\n\n"
            )

            self.output_box.insert(
                tk.END,
                f"Rows : {rows}\n"
            )

            self.output_box.insert(
                tk.END,
                f"Columns : {cols}\n\n"
            )

            self.output_box.insert(
                tk.END,
                "Target Variable : Aggregate rating\n"
            )

        except Exception as e:

            messagebox.showerror(
                "Error",
                str(e)
            )

    def train_model(self):

        if self.df is None:

            messagebox.showerror(
                "Error",
                "Please load dataset first."
            )

            return

        try:

            data = self.df.copy()

            data = data[
                [
                    "Votes",
                    "Average Cost for two",
                    "Price range",
                    "Aggregate rating"
                ]
            ]

            data.dropna(inplace=True)

            X = data[
                [
                    "Votes",
                    "Average Cost for two",
                    "Price range"
                ]
            ]

            y = data["Aggregate rating"]

            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=0.2,
                random_state=42
            )

            self.model = RandomForestRegressor(
                n_estimators=300,
                max_depth=15,
                random_state=42
            )

            self.model.fit(
                X_train,
                y_train
            )

            predictions = self.model.predict(
                X_test
            )

            mse = mean_squared_error(
                y_test,
                predictions
            )

            rmse = np.sqrt(mse)

            mae = mean_absolute_error(
                y_test,
                predictions
            )

            r2 = r2_score(
                y_test,
                predictions
            )

            self.output_box.delete(
                1.0,
                tk.END
            )

            self.output_box.insert(
                tk.END,
                "MODEL TRAINED SUCCESSFULLY\n\n"
            )

            self.output_box.insert(
                tk.END,
                f"MSE  : {mse:.4f}\n"
            )

            self.output_box.insert(
                tk.END,
                f"RMSE : {rmse:.4f}\n"
            )

            self.output_box.insert(
                tk.END,
                f"MAE  : {mae:.4f}\n"
            )

            self.output_box.insert(
                tk.END,
                f"R² Score : {r2:.4f}\n"
            )

        except Exception as e:

            messagebox.showerror(
                "Training Error",
                str(e)
            )

    def show_importance(self):

        if self.model is None:

            messagebox.showwarning(
                "Warning",
                "Train the model first."
            )

            return

        features = [
            "Votes",
            "Average Cost for two",
            "Price range"
        ]

        importance = self.model.feature_importances_

        plt.figure(figsize=(8, 5))

        plt.barh(
            features,
            importance
        )

        plt.title(
            "Feature Importance"
        )

        plt.tight_layout()

        plt.show()

    def predict_rating(self):

        if self.model is None:

            messagebox.showerror(
                "Error",
                "Please train the model first."
            )

            return

        try:

            votes = float(
                self.votes_entry.get().strip()
            )

            cost = float(
                self.cost_entry.get().strip()
            )

            price = float(
                self.price_entry.get().strip()
            )

            input_data = pd.DataFrame(
                [[votes, cost, price]],
                columns=[
                    "Votes",
                    "Average Cost for two",
                    "Price range"
                ]
            )

            prediction = self.model.predict(
                input_data
            )[0]

            prediction = round(
                prediction,
                2
            )

            self.prediction_label.config(
                text=f"Predicted Rating: {prediction} ⭐"
            )

        except ValueError:

            messagebox.showerror(
                "Input Error",
                "Please enter valid numeric values."
            )


root = tk.Tk()

app = RestaurantRatingPredictor(root)

root.mainloop()