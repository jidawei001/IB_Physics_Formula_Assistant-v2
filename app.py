from flask import Flask, render_template, request, redirect, url_for, flash
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash
import matplotlib.pyplot as plt
import math
import numpy as np

from dotenv import load_dotenv
import os

load_dotenv()


import google.generativeai as genai
import os

GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY")
print("API KEY:", GOOGLE_API_KEY)

if not GOOGLE_API_KEY:
    print("WARNING: GOOGLE_API_KEY not found.")
 
else:
    genai.configure(api_key=GOOGLE_API_KEY)




app = Flask(__name__)
app.config['SECRET_KEY'] = 'physics-assistant-secret-key'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///users.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db = SQLAlchemy(app)
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

# User Model
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(150), unique=True, nullable=False)
    password_hash = db.Column(db.String(128), nullable=False)

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# Create database tables
with app.app_context():
    db.create_all()

# Authentication Routes
@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")
        
        user_exists = User.query.filter_by(username=username).first()
        if user_exists:
            return render_template("register.html", error="Username already exists")
        
        new_user = User(username=username)
        new_user.set_password(password)
        db.session.add(new_user)
        db.session.commit()
        return redirect(url_for('login'))
        
    return render_template("register.html")

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")
        
        user = User.query.filter_by(username=username).first()
        if user and user.check_password(password):
            login_user(user)
            return redirect(url_for('main'))
        
        return render_template("login.html", error="Invalid username or password")
        
    return render_template("login.html")

@app.route("/logout")
@login_required
def logout():
    logout_user()
    return redirect(url_for('index'))


@app.route("/pendulum_graph", methods=["POST"])
@login_required
def pendulum_graph():
    g = float(request.form.get("g"))
    L_values = np.linspace(0.1, 2.0, 50)  # 长度从0.1m到2.0m
    T_values = 2 * np.pi * np.sqrt(L_values / g)

    # 保存图像到 static 文件夹
    filepath = "static/pendulum_graph.png"
    plt.figure()
    plt.plot(L_values, T_values, label="T = 2π√(L/g)")
    plt.xlabel("Length L (m)")
    plt.ylabel("Period T (s)")
    plt.title("Pendulum Period vs Length")
    plt.legend()
    plt.grid(True)
    plt.savefig(filepath)
    plt.close()

    # 跳转到新页面 pendulum_graph.html
    return render_template("pendulum_graph.html", graph="pendulum_graph.png")

@app.route("/pendulum_table", methods=["POST"])
@login_required
def pendulum_table():
    try:
        g = float(request.form.get("g"))
        if g <= 0:
            raise ValueError("g must be positive")

        # 生成摆长序列：0.1m 到 2.0m，共 10 个数据点
        L_values = np.linspace(0.1, 2.0, 10)
        T_values = 2 * np.pi * np.sqrt(L_values / g)

        # 将结果打包为 (L, T) 对
        data = [(round(L, 2), round(T, 2)) for L, T in zip(L_values, T_values)]

        return render_template("pendulum_table.html", data=data, g=g)

    except Exception as e:
        return render_template("pendulum_table.html", error=str(e))

@app.route("/", methods=["GET", "POST"])
def index():
    return render_template("index.html")

@app.route("/main", methods=["GET", "POST"])
@login_required
def main():
    return render_template("main.html")

# 常见物理公式数据库（按主题分类）
FORMULAS_DB = {
    "Mechanics": [
        {"name": "Newton's Second Law", "latex": r"F = ma"},
        {"name": "Kinetic Energy", "latex": r"E_k = \tfrac{1}{2}mv^2"},
        {"name": "Gravitational Potential Energy", "latex": r"E_p = mgh"},
        {"name": "Momentum", "latex": r"p = mv"},
        {"name": "Pendulum Period", "latex": r"T = 2\pi \sqrt{\tfrac{L}{g}}"}
    ],
    "Kinematics": [
        {"name": "SUVAT Equation 1", "latex": r"s = ut + \tfrac{1}{2}at^2"},
        {"name": "SUVAT Equation 2", "latex": r"v = u + at"},
        {"name": "SUVAT Equation 3", "latex": r"v^2 = u^2 + 2as"}
    ],
    "Electricity": [
        {"name": "Ohm's Law", "latex": r"V = IR"},
        {"name": "Electrical Power", "latex": r"P = VI"},
        {"name": "Energy in Circuits", "latex": r"E = VIt"}
    ],
    "Waves": [
        {"name": "Wave Speed", "latex": r"v = f\lambda"},
        {"name": "Snell's Law", "latex": r"n_1 \sin \theta_1 = n_2 \sin \theta_2"}
    ],
    "Thermal Physics": [
        {"name": "Heat Energy", "latex": r"Q = mc\Delta T"},
        {"name": "Ideal Gas Law", "latex": r"pV = nRT"}
    ]
}

@app.route("/formulas", methods=["GET"])
@login_required
def formulas():
    return render_template("formulas.html", formulas=FORMULAS_DB)




# 单摆公式 T = 2π√(L/g)
@app.route("/pendulum", methods=["POST"])
@login_required
def pendulum():
    L = request.form.get("L")
    g = request.form.get("g")

    try:
        L_val = float(L)
        g_val = float(g)
        if L_val <= 0 or g_val <= 0:
            result = "Error: L and g must be positive numbers."
        else:
            T = 2 * math.pi * math.sqrt(L_val / g_val)
            result = f"Pendulum period T = {T:.2f} seconds"
    except ValueError:
        result = "Error: Invalid input."

    return render_template("main.html", r=result, L=L, g=g)

# SUVAT s = ut + 0.5at^2
@app.route("/suvat", methods=["POST"])
@login_required
def suvat():
    u = request.form.get("u")
    a = request.form.get("a")
    t = request.form.get("t")

    try:
        u_val = float(u)
        a_val = float(a)
        t_val = float(t)
        s = u_val * t_val + 0.5 * a_val * t_val**2
        result = f"Displacement s = {s:.2f} meters"
    except ValueError:
        result = "Error: Invalid input."

    return render_template("main.html", r=result, u=u, a=a, t=t)

# Ohm's law I = V/R
@app.route("/ohm", methods=["POST"])
@login_required
def ohm():
    V = request.form.get("V")
    R = request.form.get("R")

    try:
        V_val = float(V)
        R_val = float(R)
        if R_val == 0:
            result = "Error: Resistance cannot be zero."
        else:
            I = V_val / R_val
            result = f"Current I = {I:.2f} A"
    except ValueError:
        result = "Error: Invalid input."

    return render_template("main.html", r=result, V=V, R=R)



# Gemini API 路由保留
@app.route("/makersuite_gen", methods=["POST"])
@login_required
def makersuite_gen():
    if not GOOGLE_API_KEY:
        return render_template("main.html", r="No API Key")

    q = request.form.get("q")

    print("用户问题:", q)   # 👈 调试

    try:
        model = genai.GenerativeModel("gemini-pro")   # 👈 改这里
        response = model.generate_content(q)

        print("Gemini返回:", response)   # 👈 调试

        reply = response.text if response else "No response"

    except Exception as e:
        print("错误:", str(e))   # 👈 关键
        reply = f"Error: {str(e)}"

    return render_template("main.html", r=reply)


if __name__ == "__main__":
    app.run(debug=True)
