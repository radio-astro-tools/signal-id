# &%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%
# Importx
# &%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%

import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as ss
import time

# &%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%
# The Noise Object
# &%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%

class Noise:
    """ 
    ...
    """

    # -=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=
    # Contents
    # -=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=

    # This is a global "representative" noise distribution width as a scalar
    scale = None   

    # This is a spatial map of the width parameter
    spatial_norm = None

    # This is the 1D spectral normalization constructed so
    # that spectral_norm[channel] * map[x,y] = noise width at
    # this point in cube

    spectral_norm = None

    # Noise distribution comaptible with scipy
    distribution = None
    distribution_shape = None

    # Map of arbitrary shapes for the distribution. 
    distribution_shape_map = None

    # A spectral cube object.  
    cube = None
    # Holds the signal to noise ratio.
    # SNR[x,y,z] = Data[x,y,z] / (scale*spectral_norm[z]*spatial_norm[x,y])
#    snr = None

    
    # -=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=
    # Initialize and infrastructure
    # -=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=

    def __init__(
        self,
        cube,
        scale=None,
        spatial_norm = None,
        spectral_norm = None,
        signal_rejection = True):

        """
        Construct a new Noise object.
        """

        self.cube = cube        
        # Defaults to assuming a Gaussian distribution.

        self.distribution = ss.norm

        if signal_rejection:
            self.signal_rejection()

        self.calculate_fit()
        
    def signal_rejection(self):
        """
        Builds a new cube object with a mask that rejects signal so we
        can do naive 
        """
        return
        
    def calculate_fit(self):
        """
        Fits the distribution of the data using the scipy.fit
        functionality.  This uses the distribution that characterizes
        the noise values.
        """
        self.distribution_shape = self.distribution.fit(self.cube.flattened())
        return

    def calculate_naive(self):
        """
        Calculates the naive values for the scale and norms under the
        assumption that the standard deviation is a rigorous method.
        """
        swapa = self.cube.get_data()
        self.scale = cube.get_flattened()
        self.spatial_norm = swapa.std(axis=0)/self.scale
        self.spectral_norm = swapa.reshape((swapa.shape[0],
                                            swapa.shape[1]*
                                            swapa.shape[2])).\
                                            std(axis=1)/self.scale
        return

    def calculate_mad(self):
        """
        Calculates the naive values for the scale and norms under the
        assumption that the standard deviation is a rigorous method.
        """
        # pull into numpy array

        self.scale = mad(self.cube.flattened())
        self.spatial_norm = mad(self.cube,axis=0)/self.scale
        self.spectral_norm = None

#        self.spectral_norm = mad(swapa.reshape((swapa.shape[0],
#                                                swapa.shape[1]*
#                                                swapa.shape[2])),axis=1)/\
#                                                self.scale
        return

    
    def cube_of_noise(self):
        """
        Generates a matched data set of pure noise with properties matching
        the stated distribution.
        """
        return self.distribution.rvs(*self.distribution_shape,
                                     size=self.cube.shape)

    def plot_noise(self):
        """
        Makes a plot of the data distribution and the estimated
        parameters of the PDF.
        """
        try:
            import matplotlib.pyplot as pl
        except ImportError:
            return

        xmin = self.distribution.ppf(1./self.cube.size,*self.distribution_shape)
        xmax = self.distribution.ppf(1-1./self.cube.size,*self.distribution_shape)
        print(xmin,xmax)
        xsamples = np.linspace(xmin,xmax,100)
        Nbins = np.min([int(np.sqrt(self.cube.size)),100])
        binwidth = (xmax-xmin)/Nbins
        pl.xlim(xmin,xmax)
        pl.hist(self.cube.flattened(),bins = Nbins,log=True)
        pl.plot(xsamples,binwidth*self.cube.size*
                self.distribution.pdf(xsamples,*self.distribution_shape),
                linewidth=4,alpha=0.75)
        pl.xlabel('Data Value')
        pl.ylabel('Number of Points')
                
#     def set_spectral_axis(
#         self,
#         val=None
#         ):
#         """
#         Set the spectral axis.
#         """
#         if val is not None:
#             self.spec_axis = val

    # -=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=
    # Generate a noise estimate
    # -=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=    
    def rolling_shape_fit(self,
                            boxsize=5):

        shape_map = np.zeros(self.cube.shape+(len(\
            self.distribution_shape),))
        iterator = np.nditer(self.cube,flags=['multi_index'])
        xoff,yoff,zoff = np.meshgrid(np.arange(-boxsize,boxsize),
                                     np.arange(-boxsize,boxsize),
                                     np.arange(-boxsize,boxsize),
                                     indexing='ij')
        while not iterator.finished:
            position = iterator.multi_index
            xmatch = xoff+position[0]
            ymatch = yoff+position[1]
            zmatch = zoff+position[2]
            inarray = (xmatch>=0)&(xmatch<self.cube.shape[0])&\
                      (ymatch>=0)&(ymatch<self.cube.shape[1])&\
                      (zmatch>=0)&(zmatch<self.cube.shape[2])
                        
            shape_map[position[0],
                      position[1],
                      position[2],
                      :]= self.distribution.fit(\
                self.cube[xmatch[inarray].ravel(),
                          ymatch[inarray].ravel(),
                          zmatch[inarray].ravel()])
            iterator.iternext()

        self.distribution_shape_map = shape_map

    def rolling_shape_mad(self,
                            boxsize=5):

        shape_map = np.zeros(self.cube.shape+(len(\
            self.distribution_shape),))
        iterator = np.nditer(self.cube,flags=['multi_index'])
        xoff,yoff,zoff = np.meshgrid(np.arange(-boxsize,boxsize),
                                     np.arange(-boxsize,boxsize),
                                     np.arange(-boxsize,boxsize),
                                     indexing='ij')

        while not iterator.finished:
            position = iterator.multi_index
            xmatch = xoff+position[0]
            ymatch = yoff+position[1]
            zmatch = zoff+position[2]
            inarray = (xmatch>=0)&(xmatch<self.cube.shape[0])&\
                      (ymatch>=0)&(ymatch<self.cube.shape[1])&\
                      (zmatch>=0)&(zmatch<self.cube.shape[2])

            shape_map[position[0],
                      position[1],
                      position[2],
                      1] = mad(self.cube[xmatch[inarray].ravel(),
                                          ymatch[inarray].ravel(),
                                          zmatch[inarray].ravel()])
            iterator.iternext()

        self.distribution_shape_map = shape_map
        
    def calc_1d(
        self, 
        method="ROBUST",
        timer=False,
        verbose=False,
        showlog=True):
        """
        Calculate a single noise estimate for a data set.
        """

        # .............................................................
        # Time the operation if requested.
        # .............................................................

        if timer:
            start=time.time()

        # .............................................................
        # Fit the 1-d noise distribution
        # .............................................................

        # Identify which values to fit - the data are valid and there
        # is no signal associated with them.

        use = self.cube.valid
        if self.signal != None:
            use *= (self.signal.data == False)
        if self.cube.signal != None:
            use *= (self.cube.signal.data == False)
        
        # Call the external noise fitter
        self.scale = est_noise_1d(
            self.cube.data[use],
            method=method)

        if timer:
            stop=time.time()
            print "Fitting the noise (1d) took ", stop-start

# &%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%
# Noise Routines
# &%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%

# These may be of general use and so are not part of the noise
# class. Instead they can be called piecemeal.


# ------------------------------------------------------------
# STASTICS HELPER PROCEDURES
# ------------------------------------------------------------

def cube_mad(cube, sigma=True, axis=None):
    """
    Return the median absolute deviation.  Axis functionality adapted
    from https://github.com/keflavich/agpy/blob/master/agpy/mad.py
    """
    if axis is None:
        med = np.median(cube.flattened())
        mad = np.median(np.abs(cube.flattened()-med))
    if axis>0:
        med = np.median(data.swapaxes(0,axis),axis=0)
        mad = np.median(np.abs(data.swapaxes(0,axis) - med),axis=0)
    else:
        med = cube.median(axis=axis)
        mad = np.median(np.abs(cube. - med),axis=axis)
    if sigma==False:
        return mad
    else:
        return mad*1.4826


def mad(cube, sigma=True, axis=None):
    """
    Return the median absolute deviation.  Axis functionality adapted
    from https://github.com/keflavich/agpy/blob/master/agpy/mad.py
    """

    data = cube.get_filled_data()
    if axis>0:
        med = np.median(data.swapaxes(0,axis),axis=0)
        mad = np.median(np.abs(data.swapaxes(0,axis) - med),axis=0)
    else:
        med = np.median(data,axis=axis)
        mad = np.median(np.abs(data - med),axis=axis)
    if sigma==False:
        return mad
    else:
        return mad*1.4826

def sigma_rob(data, iterations=1, thresh=3.0):
    """
    Iterative m.a.d. based sigma with positive outlier rejection.
    """
    noise = mad(data)
    for i in range(iterations):
        ind = (data <= thresh*noise).nonzero()
        noise = mad(data[ind])
    return noise

def sig_n_outliers(n_data, n_out=1.0, pos_only=True):
    """
    Return the sigma needed to expect n (default 1) outliers given
    n_data points.
    """
    perc = float(n_out)/float(n_data)
    if pos_only == False:
        perc *= 2.0
    return abs(ss.norm.ppf(perc))

# ------------------------------------------------------------
# Commentary
# ------------------------------------------------------------

# In theory the masked array class inside of numpy should expedite
# handling of blanked data (similarly the scipy.stats.nanmedian or
# nanstd functions). However, the masked array median operator seems
# to be either broken or infeasibly slow. This forces us into loops,
# which (shockingly) work out to be the fastest of the ways I have
# tried, but are still far from good.
    
