import csv
import tempfile
import unittest
from io import StringIO
from pathlib import Path

import pandas as pd

from src.data import load_dataset
from src.prepare_dataset import read_release, write_sanitized_dataset
from src.text import normalize_text


class TextNormalizationTests(unittest.TestCase):
    def test_markup_links_and_contact_fields_are_removed(self):
        email = (
            '<p>Reunión&nbsp; con el EQUIPO.</p><script>hiddenword()</script>'
            '<a href="https://example.invalid">Documentos</a> '
            'HTTPS://example.invalid/query?q=abc name@example.invalid '
            'site[.]example mail [at] example.invalid +1 (555) 010-1234'
        )
        normalized = normalize_text(email)
        self.assertEqual(normalized, "reunión con el equipo documentos")
        self.assertEqual(normalize_text(normalized), normalized)

    def test_malformed_markup_and_oversized_entities_remain_inert(self):
        text = "<![unknown]> Reunión &#" + "5" * 4_500 + "; confirmada"
        self.assertEqual(normalize_text(text), "reunión confirmada")


class DatasetTests(unittest.TestCase):
    def test_missing_labels_empty_text_duplicates_and_label_conflicts(self):
        with tempfile.TemporaryDirectory() as directory:
            csv_path = Path(directory) / "emails.csv"
            pd.DataFrame([
                (" Reunión   DE equipo. ", " Safe Email "),
                ("reunión de equipo!", "0"),
                ("Otro correo", "phishing"),
                ("Otro correo.", "ham"),
                ("", "1"),
                ("https://example.invalid", "1"),
                ("Texto sin etiqueta", ""),
                ("Etiqueta desconocida", "newsletter"),
                ("Aviso de demostración", "Potential Phishing"),
            ], columns=["text", "label"]).to_csv(csv_path, index=False)
            data, stats = load_dataset(csv_path)

        self.assertEqual(data.to_dict("records"), [
            {"text": "reunión de equipo", "label": 0},
            {"text": "aviso de demostración", "label": 1},
        ])
        self.assertEqual(stats["input_class_counts"], {"0": 3, "1": 4})
        self.assertEqual(stats["cleaned_class_counts"], {"0": 1, "1": 1})
        self.assertEqual(stats["dropped_invalid_label"], 2)
        self.assertEqual(stats["dropped_empty_text"], 2)
        self.assertEqual(stats["dropped_conflicting_rows"], 2)
        self.assertEqual(stats["dropped_duplicate_rows"], 1)

    def test_release_export_retains_only_text_and_label(self):
        release = StringIO()
        writer = csv.writer(release)
        writer.writerow(["subject", "body", "Label", "urls", "unused_annotation"])
        writer.writerow([" Aviso ", "https://example.invalid Texto de prueba", "1", "unsafe fields", "not used"])
        writer.writerow(["", "Texto sin asunto", "0", "", "not used"])
        writer.writerow(["Solo asunto", "", "0", "", "not used"])
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "sanitized.csv"
            self.assertEqual(write_sanitized_dataset(release.getvalue().encode("utf-8"), output), 3)
            rows = pd.read_csv(output).to_dict("records")
        self.assertEqual(rows, [
            {"text": "aviso texto de prueba", "label": 1},
            {"text": "texto sin asunto", "label": 0},
            {"text": "solo asunto", "label": 0},
        ])

    def test_release_reader_rejects_an_unverified_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "unexpected.csv"
            path.write_text("subject,body,label\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "official SpaPhish v5"):
                read_release(path)

    def test_training_data_requires_both_columns(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "wrong.csv"
            path.write_text("subject,label\nhola,0\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "text and label"):
                load_dataset(path)
