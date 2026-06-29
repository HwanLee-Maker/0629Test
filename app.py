
from flask import Flask, render_template, request
import joblib
import numpy as np
import os

app = Flask(__name__)

# 모델과 스케일러 불러오기
model = joblib.load("best_model.pkl")
scaler = joblib.load("scaler.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    # 입력값 받기
    age = float(request.form["Age"])
    gender = request.form["Gender"]
    overtime = request.form["OverTime"]
    income = float(request.form["MonthlyIncome"])

    # 인코딩
    gender = 1 if gender == "Male" else 0
    overtime = 1 if overtime == "Yes" else 0

    # 배열 생성
    data = np.array([[age, gender, overtime, income]])

    # 스케일링
    data = scaler.transform(data)

    # 예측
    result = model.predict(data)[0]

    # 결과 출력
    if result == 1:
        prediction = "이직 확률이 높습니다."
    else:
        prediction = "잔류할 가능성이 높습니다."

    return render_template("index.html", prediction=prediction)


if __name__ == "__main__":
    app.run(debug=True)