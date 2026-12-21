import re
import math
from fastapi import FastAPI, File, Query, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
import uvicorn
from config import DEFAULT_FS, HIGH_HZ
from signal_processor import process_biosignal

app = FastAPI(title="ЭКГ | Вариант 13", description="Альтернация амплитуды R-зубца")


@app.exception_handler(RequestValidationError)
async def invalid_request(request, exc):
    return JSONResponse({"status": "error", "detail": exc.errors()[0]["msg"]}, 422)


def read_column(text, column):
    values = []
    for i, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        fields = re.split(r"\s*[,;]\s*|\s+", line.strip())
        try:
            value = float(fields[column])
            if not math.isfinite(value):
                raise ValueError
        except (ValueError, IndexError):
            raise ValueError(f"Строка {i}, столбец {column}: требуется число")
        values.append(value)
    return values


@app.post("/analyze", summary="Найти R-пики и сравнить амплитуды")
def analyze(file: UploadFile = File(...), fs: float = Query(DEFAULT_FS, gt=2*HIGH_HZ),
            column: int = Query(0, ge=0)):
    try:
        if not (file.filename or "").lower().endswith((".txt", ".csv")):
            raise ValueError("Разрешены только TXT и CSV")
        values = read_column(file.file.read().decode("utf-8-sig"), column)
        return JSONResponse(dict(status="success", fs=fs, **process_biosignal(values, fs)))
    except ValueError as exc:
        return JSONResponse({"status": "error", "detail": str(exc)}, 400)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
