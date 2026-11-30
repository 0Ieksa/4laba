import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, Mock
import pandas as pd
from assistant import (ROOT, load_data, auto_eda, suggest_hypotheses, explain_metric_drop,
                       executive_summary, validate_ai, interpret, ollama_call)

class TestAssistant(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw, cls.df, cls.cleaning = load_data(ROOT/'data/mobile_app.csv')
        cls.change = explain_metric_drop(cls.df,'revenue',('2024-04-28','2024-05-04'),('2024-05-05','2024-05-11'))
        cls.facts = suggest_hypotheses(cls.df)

    def test_real_totals(self):
        self.assertEqual(len(self.df),7379)
        self.assertEqual(self.df.registrations.sum(),139793)
        self.assertEqual(self.df.sessions.sum(),1507685)
        self.assertAlmostEqual(self.df.revenue.sum(),93749.58,places=2)

    def test_eda(self):
        schema, stats, facts = auto_eda(self.raw,self.df,self.cleaning)
        self.assertEqual(schema['Пропуски'].sum(),0)
        self.assertEqual(len(schema),7)
        self.assertTrue((stats['IQR flags']>=0).all())

    def test_equal_periods(self):
        self.assertAlmostEqual(self.change['delta'],-4570.49,places=2)
        for table in self.change['tables'].values():
            self.assertAlmostEqual(table['Зміна'].sum(),self.change['delta'],places=2)

    def test_hypotheses_and_summary(self):
        self.assertEqual(len(self.facts),6)
        self.assertEqual(len(executive_summary(self.df,self.change)),4)
        self.assertTrue(all(f['evidence'] and f['next_step'] for f in self.facts))

    def test_invalid_period(self):
        with self.assertRaises(ValueError):
            explain_metric_drop(self.df,'revenue',('2024-04-28','2024-05-05'),('2024-05-05','2024-05-11'))

    def test_empty_csv(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'empty.csv';self.raw.head(0).to_csv(p,index=False)
            with self.assertRaises(ValueError): load_data(p)

    def test_missing_fields(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'bad.csv';pd.DataFrame({'date':['2024-04-05']}).to_csv(p,index=False)
            with self.assertRaises(ValueError):load_data(p)

    def test_dirty_records(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'dirty.csv';a=self.raw.head(1).copy();b=a.copy();b['sessions']=-1
            pd.concat([a,a,b]).to_csv(p,index=False)
            _,clean,meta=load_data(p)
            self.assertEqual(len(clean),1);self.assertEqual(meta['duplicates_removed'],1);self.assertEqual(meta['invalid_rows'],1)

    def valid_response(self):
        return {'items':[{'fact_id':f['fact_id'],'interpretation':'Потрібна додаткова перевірка сегмента.','next_step':'Перевірити джерело даних.'} for f in self.facts]}

    def test_valid_response(self):
        validated=validate_ai(self.valid_response(),self.facts)
        self.assertEqual([x['evidence'] for x in validated],[x['evidence'] for x in self.facts])

    def test_hallucinated_number(self):
        result=self.valid_response();result['items'][0]['interpretation']='Виручка зросла на 999%.'
        with self.assertRaises(ValueError):validate_ai(result,self.facts)
        items,status=interpret('hypotheses',self.facts,lambda *_:result)
        self.assertTrue(status.startswith('Резервний режим'));self.assertEqual(items,self.facts)

    def test_unknown_fact(self):
        result=self.valid_response();result['items'][0]['fact_id']='H999'
        with self.assertRaises(ValueError):validate_ai(result,self.facts)

    @patch('assistant.requests.post')
    def test_ollama_protocol_mock(self, post):
        response=Mock();response.json.return_value={'message':{'content':json.dumps({x['fact_id']: {k:v for k,v in x.items() if k!='fact_id'} for x in self.valid_response()['items']})}}
        post.return_value=response
        result=ollama_call('hypotheses',self.facts)
        self.assertEqual(len(validate_ai(result,self.facts)),6)
        self.assertEqual(set(post.call_args.kwargs['json']['format']['required']),{f['fact_id'] for f in self.facts})
        self.assertEqual(post.call_args.args[0],'http://127.0.0.1:11434/api/chat')

if __name__=='__main__':unittest.main()
