import numpy as np
import cv2
import operator
import base64
from string import ascii_uppercase
from flask import Flask, render_template, Response, jsonify
from spellchecker import SpellChecker
from keras.models import model_from_json

app = Flask(__name__)

class SignLanguageEngine:

    def __init__(self):
        self.spell = SpellChecker()
        self.vs = cv2.VideoCapture(0)

        self.loaded_model      = self._load_model("Models/model_new.json",     "Models/model_new.h5")
        self.loaded_model_dru  = self._load_model("Models/model-bw_dru.json",  "Models/model-bw_dru.h5")
        self.loaded_model_tkdi = self._load_model("Models/model-bw_tkdi.json", "Models/model-bw_tkdi.h5")
        self.loaded_model_smn  = self._load_model("Models/model-bw_smn.json",  "Models/model-bw_smn.h5")

        self.ct = {'blank': 0}
        for i in ascii_uppercase:
            self.ct[i] = 0

        self.blank_flag     = 0
        self.str            = ""
        self.word           = ""
        self.current_symbol = "Empty"

        print("Models loaded successfully.")

    def _load_model(self, json_path, weights_path):
        with open(json_path, "r") as f:
            model = model_from_json(f.read())
        model.load_weights(weights_path)
        return model

    def get_suggestions(self, word, n=3):
        word = word.strip().lower()
        if not word:
            return []
        candidates = self.spell.candidates(word)
        if not candidates:
            return []
        best = self.spell.correction(word)
        ordered = [best] if best else []
        for c in candidates:
            if c != best:
                ordered.append(c)
        return ordered[:n]

    def predict(self, test_image):
        test_image = cv2.resize(test_image, (128, 128))

        result      = self.loaded_model.predict(test_image.reshape(1, 128, 128, 1))
        result_dru  = self.loaded_model_dru.predict(test_image.reshape(1, 128, 128, 1))
        result_tkdi = self.loaded_model_tkdi.predict(test_image.reshape(1, 128, 128, 1))
        result_smn  = self.loaded_model_smn.predict(test_image.reshape(1, 128, 128, 1))

        prediction = {'blank': result[0][0]}
        for idx, i in enumerate(ascii_uppercase, start=1):
            prediction[i] = result[0][idx]

        prediction = sorted(prediction.items(), key=operator.itemgetter(1), reverse=True)
        self.current_symbol = prediction[0][0]

        if self.current_symbol in ('D', 'R', 'U'):
            p = {'D': result_dru[0][0], 'R': result_dru[0][1], 'U': result_dru[0][2]}
            self.current_symbol = sorted(p.items(), key=operator.itemgetter(1), reverse=True)[0][0]

        if self.current_symbol in ('D', 'I', 'K', 'T'):
            p = {'D': result_tkdi[0][0], 'I': result_tkdi[0][1], 'K': result_tkdi[0][2], 'T': result_tkdi[0][3]}
            self.current_symbol = sorted(p.items(), key=operator.itemgetter(1), reverse=True)[0][0]

        if self.current_symbol in ('M', 'N', 'S'):
            p = {'M': result_smn[0][0], 'N': result_smn[0][1], 'S': result_smn[0][2]}
            self.current_symbol = sorted(p.items(), key=operator.itemgetter(1), reverse=True)[0][0]

        if self.current_symbol == 'blank':
            for i in ascii_uppercase:
                self.ct[i] = 0

        self.ct[self.current_symbol] += 1

        if self.ct[self.current_symbol] > 60:
            ambiguous = any(
                i != self.current_symbol and abs(self.ct[self.current_symbol] - self.ct[i]) <= 20
                for i in ascii_uppercase
            )

            self.ct['blank'] = 0
            for i in ascii_uppercase:
                self.ct[i] = 0

            if ambiguous:
                return

            if self.current_symbol == 'blank':
                if self.blank_flag == 0:
                    self.blank_flag = 1
                    if self.word:
                        self.str += (" " if self.str else "") + self.word
                    self.word = ""
            else:
                if len(self.str) > 60:
                    self.str = ""
                self.blank_flag = 0
                self.word += self.current_symbol

    def apply_suggestion(self, index):
        suggestions = self.get_suggestions(self.word)
        if index < len(suggestions):
            self.str += (" " if self.str else "") + suggestions[index]
            self.word = ""

    def get_frame(self):
        ok, frame = self.vs.read()
        if not ok:
            return None, None

        frame = cv2.flip(frame, 1)
        x1 = int(0.5 * frame.shape[1])
        y1 = 10
        x2 = frame.shape[1] - 10
        y2 = int(0.5 * frame.shape[1])

        cv2.rectangle(frame, (x1 - 1, y1 - 1), (x2 + 1, y2 + 1), (255, 0, 0), 2)

        roi = frame[y1:y2, x1:x2]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 2)
        th3  = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                      cv2.THRESH_BINARY_INV, 11, 2)
        _, res = cv2.threshold(th3, 70, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        self.predict(res)

        _, buf = cv2.imencode('.jpg', frame)
        main_b64 = base64.b64encode(buf).decode('utf-8')

        res_bgr = cv2.cvtColor(res, cv2.COLOR_GRAY2BGR)
        _, buf2 = cv2.imencode('.jpg', res_bgr)
        roi_b64 = base64.b64encode(buf2).decode('utf-8')

        return main_b64, roi_b64


# ── Global engine ──────────────────────────────────────────────────────────────
engine = SignLanguageEngine()


# ── Routes ─────────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/state')
def state():
    main_b64, roi_b64 = engine.get_frame()
    suggestions = engine.get_suggestions(engine.word)
    return jsonify({
        'main_frame':  main_b64,
        'roi_frame':   roi_b64,
        'symbol':      engine.current_symbol,
        'word':        engine.word,
        'sentence':    engine.str,
        'suggestions': suggestions
    })


@app.route('/suggest/<int:index>')
def suggest(index):
    engine.apply_suggestion(index)
    return jsonify({'word': engine.word, 'sentence': engine.str})


@app.route('/clear')
def clear():
    engine.str  = ""
    engine.word = ""
    return jsonify({'status': 'cleared'})


if __name__ == '__main__':
    print("Starting Application...")
    app.run(debug=False, threaded=True)