from flask import Flask, render_template
import pandas as pd
import os

app = Flask(__name__)

@app.route('/')
def index():
    csv_path = 'attendance/attendance.csv'
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        # Sort by latest attendance
        data = df.iloc[::-1].to_dict(orient='records')
    else:
        data = []
    return render_template('index.html', attendance_data=data)

if __name__ == '__main__':
    app.run(debug=True)