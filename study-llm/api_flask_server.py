from flask import Flask, request, jsonify
from deepseek_predict_fun import predict_fun

app = Flask(__name__)
@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    print(f"data:{data}, type(data):{type(data)}")
    result = predict_fun(data)
    return jsonify(result)

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000)