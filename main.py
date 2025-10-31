import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import serial
import serial.tools.list_ports
import threading
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import csv

# -----------------------------
# Allan 方差计算函数
# -----------------------------
def allan_variance(data, dt, max_clusters=100):
    N = len(data)
    if N < 10:
        return 1e-8, [], []
    cluster_sizes = np.unique(np.logspace(0, np.log10(N//2), max_clusters, dtype=int))
    cluster_sizes = cluster_sizes[cluster_sizes > 0]
    
    allan_var = []
    taus = []
    
    for m in cluster_sizes:
        if m >= N:
            break
        usable_len = (N // m) * m
        clusters = data[:usable_len].reshape(-1, m)
        means = np.mean(clusters, axis=1)
        diff = np.diff(means)
        if len(diff) == 0:
            continue
        var = 0.5 * np.mean(diff**2)
        tau = m * dt
        allan_var.append(var)
        taus.append(tau)
    
    if not taus:
        return 1e-8, [], []
    
    taus = np.array(taus)
    allan_var = np.array(allan_var)
    
    log_tau = np.log10(taus)
    log_av = np.log10(allan_var + 1e-20)
    
    slopes = np.diff(log_av) / np.diff(log_tau)
    idx = np.argmin(np.abs(slopes + 1))
    
    if idx < len(taus) - 1:
        tau_rw = taus[idx]
        av_rw = allan_var[idx]
        Q2 = av_rw * tau_rw
    else:
        Q2 = np.mean(allan_var[:3]) * taus[0] if len(taus) > 0 else 1e-8
    
    return Q2, taus, allan_var

# -----------------------------
# 主应用程序
# -----------------------------
class IMUCalibratorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("IMU EKF 标定工具 - 自动停止版")
        self.root.geometry("1200x850")
        
        # 数据存储
        self.data_buffer = []
        self.timestamps = []
        self.acc_unit = 'unknown'
        self.gyro_unit = 'unknown'
        self.dt = 0.01
        self.is_collecting = False
        self.auto_stop_triggered = False  # ✅ 防止重复触发
        self.serial_thread = None
        self.ser = None
        
        self.create_widgets()
        
    def create_widgets(self):
        control_frame = ttk.Frame(self.root, padding="10")
        control_frame.pack(side=tk.LEFT, fill=tk.Y)

        # 串口设置
        ttk.Label(control_frame, text="串口:").grid(row=0, column=0, sticky=tk.W, pady=2)
        self.port_var = tk.StringVar()
        self.port_combo = ttk.Combobox(control_frame, textvariable=self.port_var, width=15)
        self.port_combo['values'] = [p.device for p in serial.tools.list_ports.comports()]
        self.port_combo.grid(row=0, column=1, pady=2)

        ttk.Label(control_frame, text="波特率:").grid(row=1, column=0, sticky=tk.W, pady=2)
        self.baud_var = tk.StringVar(value="115200")
        ttk.Entry(control_frame, textvariable=self.baud_var, width=17).grid(row=1, column=1, pady=2)

        ttk.Label(control_frame, text="采样间隔(s):").grid(row=2, column=0, sticky=tk.W, pady=2)
        self.dt_var = tk.StringVar(value="0.01")
        ttk.Entry(control_frame, textvariable=self.dt_var, width=17).grid(row=2, column=1, pady=2)

        self.connect_btn = ttk.Button(control_frame, text="连接串口", command=self.toggle_serial)
        self.connect_btn.grid(row=3, column=0, columnspan=2, pady=5, sticky="ew")

        ttk.Button(control_frame, text="从CSV导入", command=self.load_csv).grid(row=4, column=0, columnspan=2, pady=5, sticky="ew")

        # 目标帧数
        ttk.Label(control_frame, text="目标帧数:").grid(row=5, column=0, sticky=tk.W, pady=2)
        self.target_frames_var = tk.StringVar(value="2000")
        ttk.Entry(control_frame, textvariable=self.target_frames_var, width=17).grid(row=5, column=1, pady=2)

        # 状态显示
        self.status_label = ttk.Label(control_frame, text="状态: 未连接", foreground="gray")
        self.status_label.grid(row=6, column=0, columnspan=2, pady=2)

        # 最新数据
        ttk.Label(control_frame, text="最新一帧数据:").grid(row=7, column=0, columnspan=2, pady=(5,0))
        self.latest_data_label = tk.Text(control_frame, height=2, width=30, state='disabled', font=("Courier", 9))
        self.latest_data_label.grid(row=8, column=0, columnspan=2, pady=2)

        # 标定按钮
        ttk.Button(control_frame, text="标定 Q1 和 R", command=self.calibrate_q1_r).grid(row=9, column=0, columnspan=2, pady=5, sticky="ew")
        ttk.Button(control_frame, text="Allan 方差分析 Q2", command=self.analyze_allan).grid(row=10, column=0, columnspan=2, pady=5, sticky="ew")

        # 结果区
        self.result_text = tk.Text(control_frame, height=8, width=30)
        self.result_text.grid(row=11, column=0, columnspan=2, pady=5)

        ttk.Button(control_frame, text="生成 C 代码", command=self.generate_c_code).grid(row=12, column=0, columnspan=2, pady=5, sticky="ew")
        ttk.Button(control_frame, text="清空数据", command=self.clear_data).grid(row=13, column=0, columnspan=2, pady=5, sticky="ew")

        # 绘图区
        plot_frame = ttk.Frame(self.root)
        plot_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.fig, (self.ax1, self.ax2) = plt.subplots(2, 1, figsize=(8, 6))
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self.update_ui()

    def toggle_serial(self):
        if not self.is_collecting:
            try:
                port = self.port_var.get()
                if not port:
                    messagebox.showwarning("错误", "请选择串口")
                    return
                baud = int(self.baud_var.get())
                self.dt = float(self.dt_var.get())
                self.ser = serial.Serial(port, baud, timeout=1)
                self.is_collecting = True
                self.auto_stop_triggered = False  # ✅ 重置标志：新采集开始
                self.connect_btn.config(text="断开串口")
                self.serial_thread = threading.Thread(target=self.serial_reader, daemon=True)
                self.serial_thread.start()
            except Exception as e:
                messagebox.showerror("串口错误", str(e))
                self.is_collecting = False
        else:
            self.is_collecting = False
            if self.ser:
                self.ser.close()
            self.connect_btn.config(text="连接串口")

    def serial_reader(self):
        while self.is_collecting and self.ser and self.ser.is_open:
            try:
                line = self.ser.readline().decode('utf-8').strip()
                if line:
                    values = list(map(float, line.split(',')))
                    if len(values) == 6:
                        self.data_buffer.append(values)
                        self.timestamps.append(time.time())
                        self.detect_units(values)
            except:
                continue

    def load_csv(self):
        file_path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv")])
        if not file_path:
            return
        self.data_buffer.clear()
        self.timestamps.clear()
        with open(file_path, 'r') as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row) >= 6:
                    try:
                        values = [float(x) for x in row[:6]]
                        self.data_buffer.append(values)
                        self.timestamps.append(len(self.timestamps) * float(self.dt_var.get()))
                    except:
                        continue
        if self.data_buffer:
            self.detect_units(self.data_buffer[0])
        messagebox.showinfo("成功", f"加载 {len(self.data_buffer)} 行数据")

    def detect_units(self, data):
        ax, ay, az, gx, gy, gz = data
        acc_norm = (ax**2 + ay**2 + az**2)**0.5
        if 0.8 < acc_norm < 1.2:
            self.acc_unit = 'g'
        elif 8 < acc_norm < 12:
            self.acc_unit = 'm/s²'
        else:
            self.acc_unit = 'unknown'

        gyro_max = max(abs(gx), abs(gy), abs(gz))
        if gyro_max > 10:
            self.gyro_unit = 'dps'
        elif gyro_max < 2:
            self.gyro_unit = 'rad/s'
        else:
            self.gyro_unit = 'unknown'

    def convert_to_si(self, data):
        ax, ay, az, gx, gy, gz = data
        if self.acc_unit == 'g':
            ax *= 9.80665; ay *= 9.80665; az *= 9.80665
        if self.gyro_unit == 'dps':
            deg2rad = np.pi / 180.0
            gx *= deg2rad; gy *= deg2rad; gz *= deg2rad
        return [ax, ay, az, gx, gy, gz]

    def calibrate_q1_r(self):
        if len(self.data_buffer) < 100:
            messagebox.showwarning("数据不足", "请先采集至少100帧静止数据")
            return
            
        si_data = [self.convert_to_si(d) for d in self.data_buffer]
        si_data = np.array(si_data)
        
        gyro = si_data[:, 3:6]
        gyro_var = np.var(gyro, axis=0)
        self.Q1 = np.mean(gyro_var)
        
        acc = si_data[:, :3]
        acc_norm = np.linalg.norm(acc, axis=1, keepdims=True)
        acc_unit = acc / (acc_norm + 1e-8)
        gravity_ref = np.array([0, 0, -1])
        error = acc_unit - gravity_ref
        self.R = np.mean(error**2)
        
        self.result_text.delete(1.0, tk.END)
        self.result_text.insert(tk.END, f"Q1 (陀螺白噪声): {self.Q1:.2e} (rad/s)²\n")
        self.result_text.insert(tk.END, f"R (加速度方向噪声): {self.R:.2e}\n")

    def analyze_allan(self):
        if len(self.data_buffer) < 1000:
            messagebox.showwarning("数据不足", "Allan 分析建议至少1000帧（静止30秒以上）")
            return
            
        si_data = [self.convert_to_si(d) for d in self.data_buffer]
        si_data = np.array(si_data)
        gyro = si_data[:, 3:6]
        
        self.Q2_x, taus_x, av_x = allan_variance(gyro[:, 0], self.dt)
        self.Q2_y, taus_y, av_y = allan_variance(gyro[:, 1], self.dt)
        self.Q2_z, taus_z, av_z = allan_variance(gyro[:, 2], self.dt)
        self.Q2 = np.mean([self.Q2_x, self.Q2_y, self.Q2_z])
        
        self.result_text.insert(tk.END, f"Q2 (零偏随机游走): {self.Q2:.2e} (rad/s)²/s\n")
        
        self.ax2.clear()
        if len(taus_x) > 0:
            self.ax2.loglog(taus_x, av_x, 'r-', label='X')
            self.ax2.loglog(taus_y, av_y, 'g-', label='Y')
            self.ax2.loglog(taus_z, av_z, 'b-', label='Z')
        self.ax2.set_title("Allan Variance")
        self.ax2.set_xlabel("τ (s)")
        self.ax2.set_ylabel("σ²(τ)")
        self.ax2.legend()
        self.ax2.grid(True, which="both", ls="-")
        self.canvas.draw()

    def generate_c_code(self):
        if not hasattr(self, 'Q1') or not hasattr(self, 'Q2') or not hasattr(self, 'R'):
            messagebox.showwarning("未标定", "请先完成 Q1/R 和 Q2 标定")
            return
            
        dt = float(self.dt_var.get())
        code = f"""// IMU EKF 标定结果 - {time.strftime('%Y-%m-%d %H:%M:%S')}
IMU_QuaternionEKF_Init(
    {self.Q1:.3e}f,   // Q1: 陀螺白噪声
    {self.Q2:.3e}f,   // Q2: 零偏随机游走
    {self.R:.3e}f,    // R: 加速度方向噪声
    0.9996f,         // lambda
    {dt}f,           // dt
    0                // lpf
);"""
        self.result_text.delete(1.0, tk.END)
        self.result_text.insert(tk.END, code)
        messagebox.showinfo("成功", "C 代码已生成！")

    def clear_data(self):
        self.data_buffer.clear()
        self.timestamps.clear()
        self.result_text.delete(1.0, tk.END)
        self.ax1.clear()
        self.ax2.clear()
        self.canvas.draw()
        self.auto_stop_triggered = False  # 清空时也重置

    def auto_stop_after_target(self):
        """达到目标帧数后自动停止采集（仅触发一次）"""
        if self.is_collecting:
            self.toggle_serial()  # 安全断开
            messagebox.showinfo("采集完成", f"✅ 已采集 {len(self.data_buffer)} 帧，达到目标！\n现在可以进行标定。")

    def update_ui(self):
        # 更新状态和进度
        if self.is_collecting:
            try:
                target = int(self.target_frames_var.get())
            except:
                target = 2000
            current = len(self.data_buffer)
            progress = min(100, int(current / target * 100)) if target > 0 else 0
            self.status_label.config(text=f"采集: {current}/{target} 帧 ({progress}%)", foreground="green")

            # ✅ 关键修复：只在未触发时检查
            if current >= target and not self.auto_stop_triggered:
                self.auto_stop_triggered = True
                self.root.after(100, self.auto_stop_after_target)

        else:
            self.status_label.config(text="状态: 未连接", foreground="gray")

        # 显示最新一帧
        if self.data_buffer:
            latest = self.data_buffer[-1]
            raw_str = f"{latest[0]:.4f}, {latest[1]:.4f}, {latest[2]:.4f}, {latest[3]:.6f}, {latest[4]:.6f}, {latest[5]:.6f}"
            self.latest_data_label.config(state='normal')
            self.latest_data_label.delete(1.0, tk.END)
            self.latest_data_label.insert(tk.END, raw_str)
            self.latest_data_label.config(state='disabled')

        # 更新角速度图
        if self.data_buffer:
            si_data = [self.convert_to_si(d) for d in self.data_buffer[-500:]]
            gyro_x = [d[3] for d in si_data]
            times = list(range(len(gyro_x)))
            self.ax1.clear()
            self.ax1.plot(times, gyro_x, 'b-')
            self.ax1.set_title("Gyroscope X (rad/s) - 最近500帧")
            self.ax1.set_ylabel("ω (rad/s)")
            self.ax1.grid(True)

        self.canvas.draw()
        self.root.after(200, self.update_ui)

# -----------------------------
# 启动程序
# -----------------------------
if __name__ == "__main__":
    root = tk.Tk()
    app = IMUCalibratorApp(root)
    root.mainloop()