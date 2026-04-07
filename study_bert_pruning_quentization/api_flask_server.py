from flask import Flask, request, jsonify
from bert_predict_fun import predict_pruning, predict_quantization
from config import Config
import traceback

app = Flask(__name__)
config = Config()

@app.route('/health', methods=['GET'])
def health():
    return jsonify({"status": "ok", "message": "Server is running"})

@app.route('/predict_pruning', methods=['POST'])
def predict_pruning_route():
    try:
        data = request.get_json()
        print(f"data:{data}, type(data):{type(data)}")
        result = predict_pruning(data)
        return jsonify(result)
    except Exception as e:
        print(f"Error in predict_pruning: {e}")
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

@app.route('/predict_quantization', methods=['POST'])
def predict_quantization_route():
    try:
        data = request.get_json()
        print(f"data:{data}, type(data):{type(data)}")
        result = predict_quantization(data)
        return jsonify(result)
    except Exception as e:
        print(f"Error in predict_quantization: {e}")
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    print(f"Starting Flask server on {config.api_host}:{config.api_port}")
    app.run(host=config.api_host, port=config.api_port, debug=False)