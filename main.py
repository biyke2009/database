import joblib
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn

model = joblib.load("model (2).pkl")
scaler = joblib.load("scaler (9).pkl")

app = FastAPI(title='ddatabase Prediction API')

class DataBaseSchema(BaseModel):
    Pregnancies: int
    Glucose: float
    BloodPressure: float
    SkinThickness: float
    Insulin: float
    BMI: float
    DiabetesPedigreeFunction: float
    Age: int
    Outcome: int


@app.post("/predict")
async def predict(database: DataBaseSchema):
    database_dict = database.dict()

    features = [
        database_dict["Pregnancies"],
        database_dict["Glucose"],
        database_dict["BloodPressure"],
        database_dict["SkinThickness"],
        database_dict["Insulin"],
        database_dict["BMI"],
        database_dict["DiabetesPedigreeFunction"],
        database_dict["Age"]
    ]

    scaled_data = model.predict([features])
    pred = model.predict(scaled_data)


    return {"prediction": int(pred[0])}

if __name__ == '__main__':
    uvicorn.run(app, host='127.0.0.1', port=8000)