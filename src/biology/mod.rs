pub mod grn;
pub mod population;
pub mod vm;

pub use grn::{GeneRegulatoryNetwork, NUM_GENES};
pub use population::{BioPopulation, Cell, SpeciationReport};
pub use vm::{
    decode_dna_program, decode_dna_program_inline, execute_cell_vm, execute_cell_vm_f64, BioOp,
    EnergyLedger, GenomeTraits, ATP_DIVIDE_THRESHOLD, COST_BASAL_TICK, COST_BIND,
    COST_DIVIDE_OVERHEAD, COST_PREDATION_ATTACK, COST_SECRETE_BASE, COST_SENSE, COST_THRUST_BASE,
    MAX_PROGRAM_LEN, METABOLIC_ATP_PER_NUTRIENT, NUM_REGS, PREDATION_TRANSFER_EFFICIENCY,
    REPRODUCTIVE_ISOLATION_BITS,
};
