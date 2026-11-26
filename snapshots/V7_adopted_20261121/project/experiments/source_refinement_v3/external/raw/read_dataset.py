import pandas
import numpy

df_subworkspace_1 = pandas.read_csv('subworkspace_1.csv', index_col=0)
df_subworkspace_2 = pandas.read_csv('subworkspace_2.csv', index_col=0)

tool_dimensions = numpy.array([164.391, -43.986, 48.695])
