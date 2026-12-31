"""Synthetic checks of course coding. No research data are needed."""
import unittest
import pandas as pd
import numpy as np
from amp_resilience.scores import course

class TestCourse(unittest.TestCase):
    def test_examples(self):
        examples = [
            (0,0,0,'none'),(0,1,0,'onset'),(0,0,1,'onset'),
            (1,0,0,'remitted'),(3,0,0,'remitted'),(3,0,1,'escalated'),
            (3,1,0,'persisted'),(2,2,0,'persisted'),(2,3,0,'escalated'),
            (1,1,1,'escalated'),(3,0,np.nan,'remitted'),
            (0,np.nan,1,None),(np.nan,1,0,None)]
        frame=pd.DataFrame(examples,columns=['baseline','month2','behaviour','expected'])
        result=course(frame.baseline,frame.month2,frame.behaviour)
        for i,value in enumerate(result):
            with self.subTest(example=i+1):
                expected=frame.expected.iloc[i]
                if pd.isna(expected):
                    self.assertTrue(pd.isna(value))
                else:
                    self.assertEqual(value,expected)

if __name__=='__main__':
    unittest.main()
