import pandas as pd
import matplotlib
import selected_feats
import os
import openpyxl

##### Maybe only aggregate data in selected feats and use for the model
# also familiarize with correlations in each file

# csv_name = 'cyano_env_vars.csv'
# with open(csv, 'w', newline='') as csvfile:
#     pass

# file_path = '/Users/JasL/Downloads/water-qual-code/cyano_dset/CyanoMaxCD_environmental_vars_FINAL.xlsx'
# df = pd.read_excel(file_path, sheet_name='Data')
# df.to_csv(csv_name, index=False)
# print(df.head)

folder_path = '/Users/JasL/Downloads/water-qual-code/selected_feats'
paths = os.listdir(folder_path)
head = 'csv_'
csv_list = [head + f"{i}" for i in range(5)]

res_abbrevs = ['BHR', 'BRR', 'BVR', 'CBR', 'CCK', 'CFK', 'CHL', 'CMR', 'CRR', 'EFR', 'GRR',
               'HTR', 'MNR', 'MSR', 'NRR', 'PRR', 'RRR', 'SRR', 'TAR', 'WFR']

for index, file in enumerate(os.listdir(folder_path)):
    csv_name = csv_list[index]
    with open(csv_name, 'w', newline=''):
        pass

    file_path = paths[index] # needs a list of paths from the cyano folder that is indexable
    # when in that file, look at all the sheets using openpyxl
    wb = openpyxl.load_workbook(file_path)
    sheet_names = wb.sheet_names

    if len(sheet_names) > 5:
        # means that individ sheets are reservoirs OR nutrient data

    #### FOR THESE GOTTA DO SOME MERGING

        if any(sheet for sheet in sheet_names for res in res_abbrevs): # is this correct?
            ... 
        else: # nutrient data
            ...
    
    else:
        # find the main sheet we want
        chosen_sheet = [sheet for sheet in sheet_names if sheet == ['All_data'] or sheet == 'Reservoir_information']
        df = pd.read_excel(file_path, sheet_name=chosen_sheet)
        df.to_csv(..., index=False) # append to its own csv
