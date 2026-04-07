from flask import Flask, request, jsonify
from bert_predict_fun import predict_fun1, predict_fun2
from config import Config

app = Flask(__name__)
config = Config()

@app.route('/health', methods=['GET'])
def health():
    return jsonify({"status": "ok", "message": "Server is running"})

@app.route('/predict1', methods=['POST'])
def predict1():
    data = request.get_json()
    print(f"data: {data}, {type(data)}")
    result = predict_fun1(data)
    return jsonify(result)

@app.route('/predict2', methods=['POST'])
def predict2():
    data = request.get_json()
    print(f"data: {data}, {type(data)}")
    result = predict_fun2(data)
    return jsonify(result)

if __name__ == '__main__':
    print(f"Starting Flask server on {config.api_host}:{config.api_port}")
    app.run(host=config.api_host, port=config.api_port, debug=True)