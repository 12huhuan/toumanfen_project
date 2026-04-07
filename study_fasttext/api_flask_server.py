from flask import Flask,request,jsonify
from  fasttext_predict_fun import predict_fun
from config import Config
app=Flask(__name__)
config=Config()
@app.route('/predict',methods=['POST'])
def predict():
    data=request.get_json()
    result=predict_fun(data)
    return jsonify(result)
if __name__=='__main__':
    app.run(host=config.api_host,port=config.api_port)