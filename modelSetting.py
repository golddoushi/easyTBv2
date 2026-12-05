import paramReader
import numpy as np
from system import System_omx, System_w90, System_tb
from fileio import DOSCAR

def setWannierModel(seeds, soi=None):
    """Initialize one scalar or spinor seed, or a pair of collinear checkpoints in up/down order."""
    from pathlib import Path
    from fileio import W90WIN
    if isinstance(seeds, (str, Path)):
        seeds = [seeds]
    paths = [Path(seed).resolve() for seed in seeds]
    if len(paths) not in (1, 2) or (soi and len(paths) != 2):
        raise ValueError('Supply one scalar seed or two collinear seeds for optional SOI')
    wins = [W90WIN(str(path)+'.win') for path in paths]
    if len(paths) == 2 and any(win.spinors or win.projections != wins[0].projections for win in wins):
        raise ValueError('Expected scalar seeds with matching shell projections')
    paired = len(paths) == 2
    spin_channels = [{'up': 1, 'down': 2}.get(w.spin_channel) for w in wins]
    if paired and any(s not in (None,i) for i,s in enumerate(spin_channels,1)):
        raise ValueError('Paired Wannier seeds must be ordered up then down')
    directory = str(paths[0].parent)
    model = System_w90(directory, hamR=paths[0].name, projections=wins[0].projections,
                       getAA=False, ispin=2 if paired or wins[0].spinors else 1, spinSeparated=paired,
                       spinSeeds=list(map(str, paths)) if paired else None)
    if soi:
        model.includeSOCFromSOI(str(Path(soi).resolve()))
    return model, directory

def setDisplacedSupercell(model, supercell, displacements=None, *, epc_model=None,
                         cartesian=None, ssh=None, omitRHam=True):
    """Return an independent electronic model and the primitive model's working directory.

    Displacements are Cartesian Angstrom rows in internal-cell then POSCAR atom
    order. Three repeats or nine row-major integers specify the supercell.
    Omit the EPC and displacements together for equilibrium band folding.
    """
    from copy import deepcopy
    from pathlib import Path
    from elph import SSHModelEPC, VaspWannierCartesianEPC
    matrix = np.asarray(supercell)
    if matrix.shape == (3,):
        matrix = np.diag(matrix)
    elif matrix.shape == (9,):
        matrix = matrix.reshape(3, 3)
    if matrix.shape != (3, 3) or matrix.dtype.kind not in 'iu' or np.linalg.det(matrix) <= 0:
        raise ValueError('Expected a positive-volume integer supercell matrix')
    sources = sum(s is not None for s in (cartesian, ssh, epc_model))
    if sources > 1 or bool(sources) != (displacements is not None):
        raise ValueError('A distortion requires one EPC model and a displacement array or file')
    if cartesian is not None:
        epc_model = VaspWannierCartesianEPC(model, cartesian)
    if ssh is not None:
        epc_model = SSHModelEPC.from_bond_files(model, ssh)
    if epc_model is None:
        result = deepcopy(model)
        result.make_supercell(matrix, omitRHam=omitRHam)
    else:
        if epc_model.electronic_model is not model:
            raise ValueError('EPC and supercell must share the same equilibrium model')
        if isinstance(displacements, (str, Path)):
            displacements = np.loadtxt(displacements, ndmin=2)
        result = epc_model.displacedSupercell(matrix, displacements, omitRHam=omitRHam)
    return result, model.mainDir

def setModel():
    paramReader.readGlobalConst()
    # Pbene, spin hall conductance
    mainDir="./mcalc/CrO/"
    model=System_w90(
        mainDir=mainDir,
        #hamR="omx",
        #hamR="BNcol",
        #hamR="wannier90_mx",
        cutoff=-0.002,
        poscar="POSCAR",
        projections={
            "B":(0,),
            "O":(1,),
            "N":(0,),
            "Ge":(0,0,1,2),
            #"Mn":(0,0,0,1,1,2,),
            "Mn":(0,1,2,),
            "Sn":(0,1,),
            #"Sn":(0,0,0,1,1,2,),
            "Pb":(0,1,),
            #"Pb":(0,0,0,1,1,2,2,),
            "Pt":(0,1,2,),
            #"Pt":(0,0,1,1,2,2,),
            "C":(0,1,),
            "Cr":(0,1,2,),
            "Fe":(0,1,2,),
            "Co":(0,1,2,),
            "Mo":(2,),
            "Nb":(0,2,),
            "S":(1,),
            "Bi":(0,1,),
            "Te":(0,1,),
            #"Fe":(0,0,1,1,2,2,),
            "Cl":(1,),
            "Se":(1,),
            #"Te":(1,),
            #"Cl":(0,0,1,1,2,3),
            "H":(0,),
            #"H":(0,0,1,),
            #"Au":(0,0,0,1,1,2,2,),
            #"Sr":(0,0,0,1,1,2,2,),
            #"Ti":(0,0,0,1,1,2,),
            # "O":(0,0,1,1,2,),
        },
        ispin=2,
        spinSeparated=True,
    )
    '''
    # Symmetrize the direction-independent collinear and orbital-SOI
    # ingredients once, then assemble any requested magnetization direction.
    model.symmerizeCollinearAndSOI()
    model.getExchangeR(provenance="pauli estimate")
    magnetizationTheta ,magnetizationPhi = 5/180*np.pi, 0/180*np.pi
    model.includeSOCFromSOI(theta=magnetizationTheta,phi=magnetizationPhi,strength=1,keepRegularSpinAxis=True)
    #model.rotateExchangeDirection(theta=magnetizationTheta,phi=magnetizationPhi)
    #model.getExchangeR(provenance="explicit")
    #'''

    # include el-ph self energy
    #model.includeElectronSelfEnergy(f"{mainDir}/vaspout.h5",temperature=300.,)

    # For an independent noncollinear VASP model, rotate its SAXIS frame manually
    # NOTE: this is only for independent vasp_ncl + wannier90 scheme, DO NOT apply for vasp_std + V_soi scheme
    #model.rotateSpinBasisToGlobal(alpha=np.pi/2, beta=np.pi/2) # SAXIS = 0 1 0
    #model.rotateSpinBasisToGlobal(alpha=0, beta=np.pi/2) # SAXIS = 1 0 0
    
    #'''
    # global symmetrization
    # usage: regularized independent noncollinear model, collinear model
    # NOT for vasp_std + V_soi scheme, use the symmerizeCollinearAndSOI rather
    atomicMagMomList=[
        np.array([0, 0, 0]),
    ]*4+[
        np.array([0, 0, 1]),
    ]*3
    #model.symmerizeHamAndOverlap(
    #    atomicMagMomList=atomicMagMomList,spinor=True,print_row=(0,1,9,10,),print_col=(0,1,9,10,),
    #)
    #'''

    # modulate the SOC, exchange fields, baised fields, etc.
    #magnetizationTheta ,magnetizationPhi = 0.0, 0.0
    #model.getExchangeR(provenance="explicit")
    #model.scaleSOC(lam=0)
    #model.rotateExchangeField(projection=[(0,(0,)),(1,(0,))], theta=np.pi, phi=0.)
    #model.applyElectrostaticPotentialAtOnsites([0., 0., 0.,]) # in eV/angstrom
    '''
    # create supercell model and cut into nanoribbon
    Tmatrix=[
        [10, 0, 0], # The A1 of the supercell in the frame of primitive cell
        [ 1, 2, 0], # The A2 of the supercell in the frame of primitive cell
        [ 0, 0, 1]  # The A3 of the supercell in the frame of primitive cell
    ]
    model.make_supercell(Tmatrix)
    surfaceDir=0
    model.shiftOrigin(surfaceDir=surfaceDir,)
    model.cutEdge(cutDir=surfaceDir,)
    # add exchange splitting for edge atoms
    #model.addExchangeSplitting(edgeRegion1,[ 0.0, 0.5, 0.0])
    #model.addExchangeSplitting(edgeRegion2,[ 0.0,-0.5, 0.0])
    #exit()
    #'''
    #fermi=0  # OPNEMX generated wannier model always displays zero fermi energy
    #fermi=-0.167662613970*27.2113845 # OPENMX Ge
    #fermi=-3.85                       # OPENMX Sn topological insulator
    #fermi=-4.2                         # OPENMX Pb topological insulator
    #fermi=-0.17020527415105*27.2113845 # OPENMX PbSnH topological insulator
    #fermi=-3.89                         # OPENMX PbSn offset topological insulator
    #fermi=-0.16790565257604*27.2113845 # OPENMX Pt
    #fermi=-0.19908723865958*27.2113845 # OPENMX FeCl2
    #fermi=-0.22660759670266*27.2113845 # OPENMX AuH 111
    #fermi=-0.19580173375979*27.2113845 # OPENMX Au 111
    #fermi=-2.41861676 # VASP Sn
    #fermi=-2.5 # VASP Pb
    #fermi= 5.65354180 # VASP Ta
    #fermi= 7.72024255 # VASP W
    #fermi=10.96516405 # VASP Pt
    #fermi=-2.63611399 # VASP PbSnH
    #fermi=-2.345       # VASP PbSn
    #fermi=-3.0         # VASP 2H-FeCl2 U=2.0
    #fermi=0.95         # VASP SL-MnBi2Te4 U=4.0
    #fermi=6.44577045         # VASP Mn3Sn
    #fermi=6.65112400         # VASP Mn3SnH
    #fermi=-0.09570791         # VASP Mn3Sn_2layer
    #fermi=-0.32817881         # VASP Mn3Sn_2layer_Vsn
    #fermi=-0.27313134         # VASP Mn3Sn_2layer_Vmn
    #fermi=9.35224895           # VASP FePt
    #fermi=9.04361448           # VASP FePtH
    #fermi=-0.20789123834373*27.2113845  # OPENMX FePt
    #fermi=-0.20789123834373*27.2113845  # OPENMX FePtH
    fermi=DOSCAR(mainDir+"DOSCAR").fermi   # Fermi from DOSCAR
    #fermi=0            # model hamiltonian
    model.setFermi(fermi)

    return model, mainDir

def setFrozenChain(displacement=0., *, g=(.45, .35), K=(0., 0.), pattern=(1.,)):
    """Periodic B-site x displacements in Å. g and K are intra/intercell
    hopping derivatives in eV/Å and eV/Å². A scalar applies to both bonds.
    """
    from elph import SSHModelEPC

    weights = np.asarray(pattern, dtype=float)
    if weights.ndim != 1 or not weights.size or not np.isfinite(weights).all():
        raise ValueError("Expected a finite B-site displacement weight per cell")
    model, _ = setToymodel("chain_2sites")
    epc = SSHModelEPC.from_files(model, None)
    active = epc.alpha_R != 0
    intercell = np.any(epc.iRvec != 0, axis=1).astype(int)
    for target, coefficients in ((epc.alpha_R, g), (epc.beta_R, K)):
        pair = np.broadcast_to(np.asarray(coefficients, dtype=float), (2,))
        if not np.isfinite(pair).all():
            raise ValueError("Bond derivatives must be finite")
        target[:] = active * pair[intercell, None, None]
    u = np.zeros((weights.size * epc.natoms, 3))
    u[1::2, 0] = displacement * weights
    return setDisplacedSupercell(model, (weights.size, 1, 1), u, epc_model=epc, omitRHam=False)

def setToymodel(name):
    paramReader.readGlobalConst()
    """Spin-paired TB fixtures. The toy energy reference is zero eV."""
    if name == "chain_2sites":
        directory = "./mcalc/chain_2sites"
        system = System_tb(directory, hamR="chain", ispin=2, projections={"A": [0], "B": [0]})
        system.addExchangeSplitting([(0, (0,)), (1, (0,))],
                                    -.24 * np.array([.35, .25, np.sqrt(.815)]))
        system.addRashbaSOC()
        system.getExchangeR(provenance="explicit")
        system.setFermi(0.)
        return system, directory
    if name in ("BN_afm_soc", "BN_fm_soc", "BN_fm_rashiba"):
        directory, seed = "./mcalc/BN", name
    elif name in ("2D-random-spin-ife", "2D-rashba-ife", "rashba-prb108", "radial-prb108"):
        directory, seed = "./mcalc/" + name, "wannier90"
    else:
        raise ValueError(f"Unknown spin NPHE fixture {name}")
    system = System_tb(mainDir=directory, hamR=seed, ispin=2,
                       projections={"H": (0,), "B": (0,), "N": (0,)})
    system.setFermi(0.)
    return system, directory
