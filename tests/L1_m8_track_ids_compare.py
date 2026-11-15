import hdfstream
import numpy as np

root_dir = hdfstream.open("cosma", "/")
lc_file = root_dir["FLAMINGO/L1_m8/L1_m8/halo_lightcone/lightcone0/lightcone_halos_0006.hdf5"]
soap_file = root_dir["FLAMINGO/L1_m8/L1_m8/SOAP-HBT/halo_properties_0006.hdf5"]

N = 100000
soap_id = lc_file["InputHalos"]["SOAPIndex"][:N]
hbt_trackid_lc = lc_file["InputHalos/HBTplus"]["TrackId"][:N]
hbt_trackid_soap = soap_file["InputHalos/HBTplus"]["TrackId"][soap_id]

print(np.all(hbt_trackid_lc == hbt_trackid_soap))
